import io
import struct
from unittest.mock import MagicMock
import zlib

import pytest
from PIL import Image

import captioner
import imaging


def encode(fmt, size=(32, 24), mode="RGB", colour=(10, 20, 30), **kwargs):
    buffer = io.BytesIO()
    Image.new(mode, size, colour).save(buffer, fmt, **kwargs)
    return buffer.getvalue()


def png_header(width, height):
    """A tiny PNG that only claims to be width x height."""
    def chunk(kind, body):
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00")) + chunk(b"IEND", b""))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP", "GIF", "PPM"])
def test_supported_formats(fmt):
    info = imaging.validate_image(encode(fmt))
    assert (info.format, info.width, info.height) == (fmt, 32, 24)


@pytest.mark.parametrize("data,message", [
    (b"", "empty"),
    (b"<?php echo 1; ?>", "corrupt or is not"),
    (encode("JPEG", (200, 200))[:400], "corrupt"),
    (encode("TIFF"), "Unsupported image format"),
    (encode("PNG", (4, 40)), "at least"),
    (b"\x00" * (imaging.MAX_BYTES + 1), "larger than"),
])
def test_rejected_inputs(data, message):
    with pytest.raises(imaging.ImageError, match=message):
        imaging.validate_image(data)


@pytest.mark.parametrize("size,message", [
    ((6000, 6000), "megapixels"),        # over our limit, under Pillow's
    ((40000, 40000), "decompression bomb"),
])
def test_huge_dimensions_rejected_from_the_header(size, message):
    data = png_header(*size)
    assert len(data) < 200
    with pytest.raises(imaging.ImageError, match=message):
        imaging.validate_image(data)


def test_animation_rejected():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(
        buffer, "GIF", save_all=True,
        append_images=[Image.new("RGB", (32, 32), "blue")])
    with pytest.raises(imaging.ImageError, match="multi-frame"):
        imaging.validate_image(buffer.getvalue())


def test_read_limit(tmp_path):
    path = tmp_path / "big.png"
    path.write_bytes(b"x" * 101)
    with pytest.raises(imaging.ImageError, match="larger than"):
        imaging.read_limited(path, limit=100)


def test_exif_orientation_and_transparency():
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    rotated = imaging.to_rgb(Image, encode("JPEG", (40, 20), exif=exif))
    assert rotated.size == (20, 40) and rotated.mode == "RGB"
    clear = imaging.to_rgb(Image, encode("PNG", mode="RGBA", colour=(0, 0, 0, 0)))
    assert clear.getpixel((0, 0)) == (255, 255, 255)


def fake_model_dir(tmp_path, model_type="blip", weights="pytorch_model.bin"):
    (tmp_path / "config.json").write_text(f'{{"model_type": "{model_type}"}}', "utf-8")
    for name in ("preprocessor_config.json", "vocab.txt", weights):
        (tmp_path / name).write_bytes(b"{}")
    return tmp_path


def test_incomplete_model_directory_lists_missing_files(tmp_path):
    with pytest.raises(captioner.CaptionError, match="config.json.*pytorch_model.bin"):
        captioner.Captioner(tmp_path)


def test_non_blip_or_broken_config_rejected(tmp_path):
    with pytest.raises(captioner.CaptionError, match="not a BLIP"):
        captioner.Captioner(fake_model_dir(tmp_path, "bert"))
    (tmp_path / "config.json").write_text("{not json", "utf-8")
    with pytest.raises(captioner.CaptionError, match="unreadable"):
        captioner.Captioner(tmp_path)


@pytest.mark.parametrize("weights,safe", [("pytorch_model.bin", False),
                                          ("model.safetensors", True)])
def test_weight_format_follows_the_files_present(tmp_path, weights, safe):
    model = captioner.Captioner(fake_model_dir(tmp_path, weights=weights))
    loader = MagicMock()
    model._load_model(loader)
    assert loader.from_pretrained.call_args.kwargs == {
        "local_files_only": True, "use_safetensors": safe}


def test_hub_id_falls_back_when_no_safetensors():
    loader = MagicMock()
    loader.from_pretrained.side_effect = [OSError("no safetensors"), "model"]
    assert captioner.Captioner()._load_model(loader) == "model"
    assert loader.from_pretrained.call_args.kwargs["use_safetensors"] is False


@pytest.mark.parametrize("kwargs", [{"max_new_tokens": 200}, {"num_beams": 9}])
def test_generation_limits(kwargs):
    with pytest.raises(captioner.CaptionError, match="between"):
        captioner.Captioner().caption(encode("PNG"), **kwargs)


def test_cli_rejects_non_image_without_output(tmp_path, capsys):
    path = tmp_path / "note.jpg"
    path.write_text("not an image", "utf-8")
    assert captioner.main([str(path)]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "Cannot decode" in out.err
