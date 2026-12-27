"""Offline, opt-in image captioning with a real BLIP checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys

DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"


class CaptionError(Exception):
    """No caption could be produced."""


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


def caption_image(path, model_dir=None, max_new_tokens=40):
    path = Path(path)
    if not path.is_file():
        raise CaptionError(f"Local image file not found: {path}")
    if not 1 <= max_new_tokens <= 128:
        raise CaptionError("max_new_tokens must be between 1 and 128.")
    if model_dir is not None:
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise CaptionError(f"Local model directory not found: {model_dir}")
    model_id = str(model_dir.resolve()) if model_dir is not None else DEFAULT_MODEL
    Image, torch, Processor, Model = load_dependencies()
    try:
        with Image.open(path) as source:
            source.load()
            image = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise CaptionError(f"Cannot decode image: {exc}") from exc
    try:
        processor = Processor.from_pretrained(model_id, local_files_only=True)
        model = Model.from_pretrained(
            model_id, local_files_only=True, use_safetensors=True
        )
        model.eval()
        inputs = processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=max_new_tokens)
        caption = processor.decode(tokens[0], skip_special_tokens=True).strip()
    except Exception as exc:
        # Never substitute metadata, sample text, or guessed descriptions.
        raise CaptionError(f"Offline BLIP inference failed: {exc}") from exc
    finally:
        image.close()
    if not caption:
        raise CaptionError("BLIP returned an empty caption.")
    return {"image": str(path), "model": model_id, "caption": caption}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local image file")
    parser.add_argument("--model-dir", type=Path,
                        help="Local BLIP directory; otherwise use cached base model")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    args = parser.parse_args(argv)
    try:
        result = caption_image(args.image, args.model_dir, args.max_new_tokens)
    except CaptionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
