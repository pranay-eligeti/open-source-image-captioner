# Offline image captioner

Describe a local image in one sentence without sending it anywhere: useful for
drafting alt text or rough labels, with a person checking the result. It runs the
pretrained Salesforce BLIP base captioning model on a CPU, through a CLI or a
small Streamlit UI. A caption is only ever model output; if anything fails you
get an error, never a substitute description.

## Architecture

```mermaid
flowchart LR
    A[Upload or file path] --> B{Size, format, pixel count,<br/>integrity}
    B -->|rejected| X[Error, no caption]
    B --> C[RGB decode: EXIF rotation,<br/>transparency on white]
    M[Local BLIP checkpoint] --> N{Required files present<br/>and model_type = blip}
    N -->|no| X
    C --> D[BLIP processor and generate, CPU]
    N --> D
    D --> E[Caption in CLI JSON or UI]
```

| File | Role |
|---|---|
| `imaging.py` | Validation and decoding of untrusted images |
| `captioner.py` | Model checks, loading, generation, CLI |
| `app.py` | Streamlit UI |
| `evaluate.py` | Runs the samples and writes `results/` |
| `make_samples.py` | Draws the sample drawings, copies the bundled photos |

## Setup

Python 3.11.

```bash
python -m pip install -r requirements.txt
```

The model weights (about 1 GB) are not in this repository and the code never
downloads them. Get them once from
[Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)
(check its licence there), for example:

```bash
huggingface-cli download Salesforce/blip-image-captioning-base --local-dir models/blip-base
export BLIP_MODEL_DIR=models/blip-base      # PowerShell: $env:BLIP_MODEL_DIR="models\blip-base"
```

Without `BLIP_MODEL_DIR` or `--model-dir`, only an existing Hugging Face cache is
used. The download command is the standard Hugging Face CLI and was not re-run as
part of this repository's checks.

## Run

```bash
python captioner.py samples/photo_china.jpg
python captioner.py samples/drawing_house.png --num-beams 3
python -m streamlit run app.py               # http://127.0.0.1:8501
```

A 30-second walkthrough is in [DEMO.md](DEMO.md).

## Tests

```bash
python -m pip install -r requirements-ci.txt
python -m pytest -q
```

These need no torch and no weights; the model is replaced by test doubles. With
`BLIP_MODEL_DIR` set and `requirements.txt` installed, `test_real_model.py` also
captions a photo with the real model, directly and through the UI.

## Results

Reproduce with `python evaluate.py --model-dir <dir>`. Raw data:
[`results/captions.json`](results/captions.json).

![Sample images with the captions the model produced](results/contact_sheet.png)

Photos in this sheet: pagoda by danielbuechele and flower by vultilion, both
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), resized with captions
added; Grace Hopper portrait, U.S. Navy, public domain
([details](samples/ATTRIBUTION.md)).

| Image | Greedy caption | Verdict | Beam width 3 caption | Verdict |
|---|---|---|---|---|
| Red circle, blue square | the flag of france | wrong | a red and blue circle on a white background | partial |
| House drawing | a house with a tree in the fore | partial | a house with a tree in front of it | partial |
| Sailboat drawing | a sailboat floating in the ocean | correct | a sail boat floating in the ocean | correct |
| Unlabelled bar chart | a bar chart with the number of people in each region | partial | same | partial |
| Portrait (Grace Hopper) | a woman in a uniform standing in front of an american flag | correct | an older woman in a military uniform standing in front of an american flag | correct |
| Pagoda | a pagoda tower | correct | a view of a pagoda tower in the middle of a lake | partial |
| Flower | two orange flowers | correct | two orange flowers with green leaves in the background | correct |

| Setting | Correct / partial / wrong | Keyword hits | Median inference |
|---|---|---|---|
| Greedy | 4 / 2 / 1 | 5 of 7 | 1.4 s |
| Beam width 3 | 3 / 4 / 0 | 5 of 7 | 2.5 s |

How to read this:

- Seven images is a qualitative check, **not an accuracy measurement**. Verdicts
  are the author's own judgement ([`samples/verdicts.json`](samples/verdicts.json)).
- The model invents detail: a chart with no labels became "people in each region".
- Longer captions from beam search added a wrong spatial claim on the pagoda.
- Keywords were written before the run. The matcher was then fixed to accept
  plurals ("flowers"), and the hits recomputed on the same captions.
- Timings: 16 logical CPUs, 4 torch threads, median of 3 runs, on a machine
  shared with other work. They exclude start-up. A later re-run in a fresh
  virtual environment ([`results/captions_rerun.json`](results/captions_rerun.json))
  gave identical captions but medians of 3.6 s (greedy) and 7.1 s (beam 3), so
  treat the timings as dependent on machine load.
- A one-off CLI call is much slower: three runs took 33-43 s from start to
  finish, of which 3-6 s was inference
  ([`results/cli_timing.json`](results/cli_timing.json)). The rest is importing
  the libraries and loading the model.

Image sources and licences: [`samples/ATTRIBUTION.md`](samples/ATTRIBUTION.md).

## Input handling

| Check | Behaviour |
|---|---|
| Size | Over 10 MB is rejected after reading at most 10 MB + 1 byte |
| Format | Detected from content, not extension: JPEG, PNG, WEBP, BMP, GIF, PPM |
| Decompression bombs | Over 25 megapixels is rejected from the header, before decoding |
| Corrupt or truncated files | Rejected by a full decode |
| Animated images | Rejected |
| Model directory | Missing files are named; a non-BLIP checkpoint is refused |

## Trade-offs

- **BLIP base** runs on an ordinary CPU; larger captioners describe more but need
  more memory or a GPU.
- **`pytorch_model.bin`** is the weight file used here. It is loaded with torch's
  restricted `weights_only` loader; `model.safetensors` is preferred when present.
- **Greedy by default:** faster; beam search is a slider and a flag.

## Limitations

- Captions can be wrong or invented. Do not use them unreviewed for accessibility,
  moderation or identification.
- English only, no OCR, no batch or video processing.
- The UI is for local, single-user use and has no authentication. Each upload is
  decoded in the server process.

## Cost

No API fees. About 1 GB of disk for the weights, RAM and local electricity.
