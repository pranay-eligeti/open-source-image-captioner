"""Offline image captioning with a real BLIP checkpoint on CPU."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from imaging import CaptionError, ImageError, read_limited, to_rgb, validate_image

__all__ = ["CaptionError", "Captioner", "ImageError", "caption_image", "main"]

DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"
REQUIRED_MODEL_FILES = ("config.json", "preprocessor_config.json")
TOKENIZER_FILES = ("tokenizer.json", "vocab.txt")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def load_dependencies():
    # Set before importing Hugging Face; never fetch weights or send telemetry.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        from PIL import Image
        import torch
        from transformers import BlipProcessor, BlipForConditionalGeneration
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise CaptionError(
            f"BLIP dependencies unavailable ({exc}). Install compatible Pillow, "
            "torch and transformers builds; no caption generated."
        ) from exc
    return Image, torch, BlipProcessor, BlipForConditionalGeneration


def check_model_dir(model_dir) -> Path:
    """Fail early, with the missing file names, if a local checkpoint is unusable."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise CaptionError(f"Local model directory not found: {model_dir}")
    missing = [name for name in REQUIRED_MODEL_FILES if not (model_dir / name).is_file()]
    if not any((model_dir / name).is_file() for name in TOKENIZER_FILES):
        missing.append(" or ".join(TOKENIZER_FILES))
    if not any((model_dir / name).is_file() for name in WEIGHT_FILES):
        missing.append(" or ".join(WEIGHT_FILES))
    if missing:
        raise CaptionError(f"Model directory {model_dir} is missing: {', '.join(missing)}")
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model_type = config.get("model_type")
    except (OSError, ValueError, AttributeError) as exc:
        raise CaptionError(f"Model config.json is unreadable or invalid: {exc}") from exc
    if model_type != "blip":
        raise CaptionError(f"Model directory is not a BLIP checkpoint "
                           f"(model_type={model_type!r}).")
    return model_dir


class Captioner:
    """Loads the processor and model once, then captions validated image bytes."""

    def __init__(self, model_dir=None):
        self.model_dir = None if model_dir is None else check_model_dir(model_dir)
        self.model_id = (DEFAULT_MODEL if self.model_dir is None
                         else str(self.model_dir.resolve()))
        self._deps = None
        self._loaded = None
        self.load_seconds = None

    def _dependencies(self):
        if self._deps is None:
            self._deps = load_dependencies()
        return self._deps

    def _load_model(self, Model):
        if self.model_dir is not None:
            # safetensors when present; otherwise the .bin file, which torch
            # loads with its restricted (weights_only) unpickler.
            safe = (self.model_dir / "model.safetensors").is_file()
            return Model.from_pretrained(
                self.model_id, local_files_only=True, use_safetensors=safe)
        try:
            return Model.from_pretrained(
                self.model_id, local_files_only=True, use_safetensors=True)
        except OSError:
            return Model.from_pretrained(
                self.model_id, local_files_only=True, use_safetensors=False)

    def load(self):
        if self._loaded is None:
            _, _, Processor, Model = self._dependencies()
            started = time.perf_counter()
            try:
                processor = Processor.from_pretrained(self.model_id, local_files_only=True)
                model = self._load_model(Model)
                model.eval()
            except Exception as exc:
                raise CaptionError(f"Offline BLIP inference failed: could not load "
                                   f"the model ({exc})") from exc
            self.load_seconds = time.perf_counter() - started
            self._loaded = processor, model
        return self._loaded

    def caption(self, data: bytes, max_new_tokens=40, num_beams=1) -> dict:
        if not 1 <= max_new_tokens <= 128:
            raise CaptionError("max_new_tokens must be between 1 and 128.")
        if not 1 <= num_beams <= 5:
            raise CaptionError("num_beams must be between 1 and 5.")
        info = validate_image(data)
        Image, torch, _, _ = self._dependencies()
        image = to_rgb(Image, data)
        try:
            processor, model = self.load()
            started = time.perf_counter()
            inputs = processor(images=image, return_tensors="pt")
            options = {"max_new_tokens": max_new_tokens}
            if num_beams > 1:
                options["num_beams"] = num_beams
            with torch.inference_mode():
                tokens = model.generate(**inputs, **options)
            text = processor.decode(tokens[0], skip_special_tokens=True).strip()
            latency_ms = (time.perf_counter() - started) * 1000
        except CaptionError:
            raise
        except Exception as exc:
            # Never substitute metadata, sample text, or guessed descriptions.
            raise CaptionError(f"Offline BLIP inference failed: {exc}") from exc
        finally:
            image.close()
        if not text:
            raise CaptionError("BLIP returned an empty caption.")
        return {"model": self.model_id, "caption": text, "format": info.format,
                "width": info.width, "height": info.height,
                "latency_ms": round(latency_ms, 1)}


def caption_image(path, model_dir=None, max_new_tokens=40, num_beams=1):
    path = Path(path)
    if not path.is_file():
        raise CaptionError(f"Local image file not found: {path}")
    if not 1 <= max_new_tokens <= 128:
        raise CaptionError("max_new_tokens must be between 1 and 128.")
    captioner = Captioner(model_dir)
    data = read_limited(path)
    return {"image": str(path), **captioner.caption(data, max_new_tokens, num_beams)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local image file")
    parser.add_argument("--model-dir", type=Path,
                        default=os.environ.get("BLIP_MODEL_DIR") or None,
                        help="Local BLIP directory (or set BLIP_MODEL_DIR); "
                             "otherwise the cached Hugging Face base model")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--num-beams", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        result = caption_image(args.image, args.model_dir, args.max_new_tokens,
                               args.num_beams)
    except CaptionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
