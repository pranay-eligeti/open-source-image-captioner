import io
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import captioner  # noqa: E402

APP = str(Path(__file__).parent / "app.py")


class FakeCaptioner:
    """Test double. Its text is obviously not a model prediction."""

    def __init__(self, model_dir=None):
        pass

    def load(self):
        pass

    def caption(self, data, max_new_tokens, num_beams):
        return {"caption": "TEST DOUBLE CAPTION", "latency_ms": 1.0}


class BrokenCaptioner(FakeCaptioner):
    def load(self):
        raise captioner.CaptionError("Model directory is missing: config.json")


def click_sample(fake):
    st.cache_resource.clear()
    with patch.object(captioner, "Captioner", fake):
        app = AppTest.from_file(APP, default_timeout=60)
        app.run()
        assert not app.exception and app.info
        app.selectbox[0].select("drawing_shapes.png")
        app.run()
        app.button[0].click().run()
    st.cache_resource.clear()
    assert not app.exception
    return app


def test_sample_is_captioned():
    app = click_sample(FakeCaptioner)
    assert "TEST DOUBLE CAPTION" in [t.value for t in app.main.text]


def test_model_problem_is_shown_and_no_caption_appears():
    app = click_sample(BrokenCaptioner)
    assert "missing: config.json" in app.error[0].value
    assert not app.subheader


def test_preview_is_rotated_like_the_model_input():
    from PIL import Image

    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, as phone cameras often do
    Image.new("RGB", (3000, 2000), "red").save(buffer, "JPEG", exif=exif)
    shown = []
    with patch("streamlit.image", lambda image, **kwargs: shown.append(image.size)), \
            patch("streamlit.file_uploader",
                  lambda *args, **kwargs: io.BytesIO(buffer.getvalue())):
        app = AppTest.from_file(APP, default_timeout=60)
        app.run()
    assert not app.exception and not app.error
    assert shown == [(2000, 3000)]
