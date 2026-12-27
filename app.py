"""Local Streamlit UI: upload or pick an image, caption it with BLIP."""
import os
from pathlib import Path

from PIL import Image
import streamlit as st

import captioner
from imaging import (MAX_BYTES, MAX_PIXELS, CaptionError, read_limited, to_rgb,
                     validate_image)

SAMPLES = Path(__file__).resolve().parent / "samples"
NONE = "(none)"


@st.cache_resource(show_spinner=False)
def get_captioner(model_dir):
    model = captioner.Captioner(model_dir)
    model.load()
    return model


def sample_names():
    return sorted(p.name for p in SAMPLES.glob("*") if p.suffix in {".png", ".jpg"})


def main():
    st.set_page_config(page_title="Offline image captioner", layout="centered")
    st.title("Offline image captioner")
    st.caption("BLIP base on your CPU. Images stay on this machine. "
               "Captions are model predictions and can be wrong.")

    model_dir = os.environ.get("BLIP_MODEL_DIR") or None
    with st.sidebar:
        max_tokens = st.slider("Maximum new tokens", 5, 80, 40)
        beams = st.slider("Beam width (1 = greedy)", 1, 5, 1)
        st.text("Model: " + (Path(model_dir).name if model_dir
                             else captioner.DEFAULT_MODEL))

    upload = st.file_uploader(
        f"Upload an image (max {MAX_BYTES // (1024 * 1024)} MB, "
        f"{MAX_PIXELS // 1_000_000} MP)",
        type=["jpg", "jpeg", "png", "webp", "bmp", "gif", "ppm"])
    sample = st.selectbox("or choose a bundled sample", [NONE, *sample_names()])

    try:
        if upload is not None:
            data, label = upload.getvalue(), "uploaded image"
        elif sample != NONE:
            data, label = read_limited(SAMPLES / sample), sample
        else:
            st.info("Upload an image or choose a sample to begin.")
            return
        info = validate_image(data)
        # Preview what the model sees. Given raw bytes, st.image drops the EXIF
        # rotation when it shrinks a wide photo, showing it sideways.
        preview = to_rgb(Image, data)
    except CaptionError as exc:
        st.error(str(exc))
        return

    st.image(preview, caption=f"{info.format}, {info.width}x{info.height}")
    if not st.button("Generate caption", type="primary"):
        return
    try:
        with st.spinner("Running BLIP (the first run loads the model)..."):
            result = get_captioner(model_dir).caption(data, max_tokens, beams)
    except CaptionError as exc:
        st.error(str(exc))
        return
    st.subheader("Model caption")
    # st.text: model output is never interpreted as Markdown or HTML.
    st.text(result["caption"])
    st.caption(f"{label}: inference took {result['latency_ms']:.0f} ms. "
               "Check the caption against the image before using it.")


main()
