# 07 - Offline image captioner

Caption a local image with the real optional Salesforce BLIP base image-captioning checkpoint via Hugging Face Transformers. No cloud calls, accounts, keys, metadata-based guesses, or fallback captions. The original synthetic `demo.ppm` is a 96×64 geometric scene, not third-party media.

## Architecture

```mermaid
flowchart LR
    A[Local image] --> B[Validate and decode RGB]
    B --> C[BLIP processor]
    D[Local or cached safetensors checkpoint] --> E[BLIP CPU inference]
    C --> E
    E --> F[Decode generated tokens]
    F --> G[JSON caption]
    B -->|Failure| H[Stderr and exit 2]
    E -->|Missing dependencies or weights| H
```

## Run and test (Python 3.14)

From this directory:

```powershell
python -B -m unittest -v
python -B captioner.py demo.ppm
```

To enable real inference, install compatible packages into your Python environment and supply an independently obtained, trusted local BLIP base checkpoint (config, processor/tokenizer, safetensors weights). The optional model and libraries are **not bundled**; this project never downloads them.

```powershell
python -m pip install -r requirements-optional.txt
python -B captioner.py demo.ppm --model-dir "C:\path\to\local-blip"
```

Without `--model-dir`, only an existing local cache of `Salesforce/blip-image-captioning-base` is consulted. Successful inference emits JSON with image, model and caption. Any unavailable dependency, missing weights, invalid image, inference error or empty response yields no caption and exit 2. Use your own or authorized images and checkpoint; no protected media is included.

## Actual evidence

Verified on Windows / Python 3.14.6:

- **9/9 unit tests passed** (exit 0); mocked backend contract, missing dependency/weights, bad input, empty output, CLI failure.
- Pillow verified the sample as PPM (96, 64).
- Real demo command exit **2**: `ERROR: BLIP dependencies unavailable (No module named 'torch')...` with empty stdout. Transformers is also absent. **No real caption was generated.** Mocked tests verify plumbing, not model quality or successful real inference.
- See `EVIDENCE.txt` for captured command output and exit codes.

## 30-second demo

0–8 s: show the synthetic image and run `python -B captioner.py demo.ppm`. 8–18 s: show actual JSON if dependencies and weights are installed, otherwise the explicit error. 18–30 s: run tests and show the no-caption failure assertion.

## Costs and limitations

$0 external API fees; local electricity, memory, model storage and package setup are your costs. CPU-only; latency depends on hardware. Compatible PyTorch/Transformers/Pillow builds and a safetensors checkpoint are required; Python 3.14 wheel availability is platform-dependent. Real model latency/quality were not measured here. BLIP can misidentify objects, omit details, and hallucinate even when working; captions are model predictions, not verified facts. No OCR, batch API or video support.
