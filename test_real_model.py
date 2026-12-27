"""Real BLIP inference. Skipped unless torch and local weights are available.

Set BLIP_MODEL_DIR to a local checkpoint to run it.
"""
import os
from pathlib import Path

import pytest

import captioner

SAMPLES = Path(__file__).parent / "samples"
MODEL_DIR = os.environ.get("BLIP_MODEL_DIR")


@pytest.mark.skipif(not MODEL_DIR, reason="BLIP_MODEL_DIR is not set")
def test_real_blip_captions_a_photo():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    result = captioner.caption_image(SAMPLES / "photo_flower.jpg", MODEL_DIR)
    assert "flower" in result["caption"].lower()
