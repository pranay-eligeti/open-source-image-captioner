"""Validation and decoding of untrusted image files (no model code here)."""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import warnings

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
MIN_SIDE = 8
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF", "PPM")
# EXIF orientation value -> Pillow transpose method number.
ORIENTATION = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}


class CaptionError(Exception):
    """No caption could be produced."""


class ImageError(CaptionError):
    """The input image was rejected."""


@dataclass(frozen=True)
class ImageInfo:
    format: str
    width: int
    height: int
    size_bytes: int


def read_limited(path, limit=MAX_BYTES) -> bytes:
    """Read at most ``limit`` bytes; reject anything larger."""
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(limit + 1)
    except OSError as exc:
        raise ImageError(f"Cannot read image file: {exc.strerror}") from exc
    if len(data) > limit:
        raise ImageError(f"Image is larger than the {limit // (1024 * 1024)} MB limit.")
    return data


def validate_image(data: bytes) -> ImageInfo:
    """Check size, real format (not extension), dimensions and integrity."""
    from PIL import Image

    if not data:
        raise ImageError("Cannot decode image: the file is empty.")
    if len(data) > MAX_BYTES:
        raise ImageError(f"Image is larger than the {MAX_BYTES // (1024 * 1024)} MB limit.")
    try:
        with warnings.catch_warnings():
            # Our own, stricter pixel limit is enforced below from the header.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                fmt, (width, height) = probe.format, probe.size
                frames = getattr(probe, "n_frames", 1)
            if fmt not in ALLOWED_FORMATS:
                raise ImageError(f"Unsupported image format: {fmt}. "
                                 f"Allowed: {', '.join(ALLOWED_FORMATS)}.")
            if width * height > MAX_PIXELS:
                raise ImageError(f"Image is {width}x{height}; the limit is "
                                 f"{MAX_PIXELS // 1_000_000} megapixels.")
            if min(width, height) < MIN_SIDE:
                raise ImageError(f"Image is {width}x{height}; each side needs "
                                 f"at least {MIN_SIDE} pixels.")
            if frames > 1:
                raise ImageError("Animated or multi-frame images are not supported.")
            # A full decode catches truncated and corrupt pixel data.
            with Image.open(io.BytesIO(data)) as full:
                full.load()
    except ImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageError("Cannot decode image: dimensions look like a "
                         "decompression bomb.") from exc
    except Exception as exc:  # Pillow plugins raise many exception types.
        raise ImageError("Cannot decode image: the file is corrupt or is not "
                         "an image.") from exc
    return ImageInfo(fmt, width, height, len(data))


def to_rgb(Image, data: bytes):
    """Decode to RGB, applying EXIF orientation and flattening transparency."""
    try:
        with Image.open(io.BytesIO(data)) as source:
            source.load()
            method = ORIENTATION.get(source.getexif().get(0x0112))
            oriented = source if method is None else source.transpose(method)
            if oriented.mode in ("RGBA", "LA", "PA") or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                canvas.alpha_composite(rgba)
                return canvas.convert("RGB")
            return oriented.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageError(f"Cannot decode image: {exc}") from exc
