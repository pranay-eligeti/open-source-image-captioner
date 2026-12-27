"""Run real BLIP inference on samples/ and write results/.

Usage: python evaluate.py --model-dir PATH [--repeats 3]
Writes results/captions.json and results/contact_sheet.png.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import statistics
import textwrap

from captioner import Captioner
from imaging import read_limited

ROOT = Path(__file__).resolve().parent
SAMPLES, RESULTS = ROOT / "samples", ROOT / "results"
SETTINGS = {"greedy": 1, "beam3": 3}


def keyword_hit(caption, expect):
    words = set(re.findall(r"[a-z]+", caption.lower()))
    words |= {w[:-1] for w in words if w.endswith("s")}  # plurals
    return all(words & set(group) for group in expect)


def contact_sheet(rows, path):
    from PIL import Image, ImageDraw, ImageFont

    width, thumb, text_h, cols = 380, 270, 90, 2
    lines = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (width * cols, lines * (thumb + text_h)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for i, row in enumerate(rows):
        x, y = (i % cols) * width, (i // cols) * (thumb + text_h)
        with Image.open(SAMPLES / row["image"]) as source:
            small = source.convert("RGB")
        small.thumbnail((width - 20, thumb - 10))
        sheet.paste(small, (x + (width - small.width) // 2, y + 5))
        text = [row["image"]]
        for name in SETTINGS:
            text += textwrap.wrap(f"{name}: {row['captions'][name]['caption']}", 50)
        for n, line in enumerate(text[:5]):
            draw.text((x + 10, y + thumb + n * 17), line, fill="black", font=font)
    sheet.save(path, optimize=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=os.environ.get("BLIP_MODEL_DIR") or None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4,
                        help="Torch CPU threads; fewer avoids oversubscription")
    args = parser.parse_args(argv)

    import torch
    import transformers

    torch.set_num_threads(args.threads)
    references = json.loads((SAMPLES / "references.json").read_text("utf-8"))["images"]
    verdict_file = SAMPLES / "verdicts.json"
    verdicts = json.loads(verdict_file.read_text("utf-8")) if verdict_file.exists() else {}
    captioner = Captioner(args.model_dir)
    captioner.load()
    # One throwaway inference so first-call setup does not skew the timings.
    captioner.caption(read_limited(SAMPLES / next(iter(references))))

    rows = []
    for name, ref in references.items():
        data = read_limited(SAMPLES / name)
        captions = {}
        for setting, beams in SETTINGS.items():
            runs = [captioner.caption(data, num_beams=beams) for _ in range(args.repeats)]
            text = runs[0]["caption"]
            judged = verdicts.get(name, {}).get(text)
            captions[setting] = {
                "caption": text,
                "stable_across_repeats": len({r["caption"] for r in runs}) == 1,
                "median_latency_ms": round(statistics.median(r["latency_ms"] for r in runs), 1),
                "keyword_hit": keyword_hit(text, ref["expect"]),
                "manual_verdict": judged["verdict"] if judged else "unjudged",
                "manual_note": judged["note"] if judged else None,
            }
        rows.append({"image": name, "reference": ref["reference"],
                     "width": runs[0]["width"], "height": runs[0]["height"],
                     "captions": captions})
        print(name, {k: v["caption"] for k, v in captions.items()})

    summary = {}
    for setting in SETTINGS:
        items = [r["captions"][setting] for r in rows]
        summary[setting] = {
            "images": len(items),
            "keyword_hits": sum(i["keyword_hit"] for i in items),
            "manual_verdicts": {v: sum(i["manual_verdict"] == v for i in items)
                                for v in ("correct", "partial", "wrong", "unjudged")},
            "median_latency_ms": round(statistics.median(i["median_latency_ms"]
                                                         for i in items), 1),
        }
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": Path(captioner.model_id).name,
        "device": "cpu",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "torch_threads": torch.get_num_threads(),
        "logical_cpus": os.cpu_count(),
        "model_load_seconds": round(captioner.load_seconds, 2),
        "repeats": args.repeats,
        "note": "Shared development machine; other work may have been running.",
        "summary": summary, "results": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "captions.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    contact_sheet(rows, RESULTS / "contact_sheet.png")
    print(json.dumps(summary, indent=2), f"load={report['model_load_seconds']}s")


if __name__ == "__main__":
    main()
