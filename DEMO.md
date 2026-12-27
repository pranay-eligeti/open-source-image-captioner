# 30-second demo

Before recording: install `requirements.txt`, point `BLIP_MODEL_DIR` at a local
BLIP base checkpoint, and start the UI once so the model is already loaded.

```bash
export BLIP_MODEL_DIR=/path/to/blip-image-captioning-base
python -m streamlit run app.py          # http://127.0.0.1:8501
```

| Time | Action |
|---|---|
| 0-8 s | Choose `photo_flower.jpg`, press **Generate caption**. |
| 8-16 s | Choose `drawing_bar_chart.png`, generate: show that the model gets this one wrong. |
| 16-23 s | Show the JSON from `python captioner.py samples/photo_china.jpg` (run it beforehand: a cold start loads torch and the model and can take over a minute). |
| 23-30 s | `python captioner.py README.md` to show the rejection: non-images give an error and no caption. |
