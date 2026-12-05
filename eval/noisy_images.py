"""Accuracy on degraded photos (rubric D3): blur, rotation, low light, sensor noise, heavy JPEG.

Takes the CORD receipts, makes a degraded copy of each, runs the chosen extraction systems on
the clean and the degraded copies, and scores both the same way (only the fields a receipt
labels). Nothing is tuned on the noisy copies, and a failed output counts as wrong.

Usage:
  python -m eval.noisy_images --images data/cord/images --labels data/cord/labels \
      --meta data/cord/meta --split test --systems ocr_rules ocr_llm --out results/noisy_cord.json
Add --limit 30 to use only the first 30 receipts (the LLM systems are slow).
"""
from __future__ import annotations

import argparse
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from eval.metrics import load_gold, load_masks, score_system
from eval.split import assign_split

KINDS = ["blur", "rotate", "dark", "noise", "jpeg"]


def make_noisy(im: Image.Image, kind: str, seed: int = 0) -> Image.Image:
    im = im.convert("RGB")
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=2.5))
    if kind == "rotate":
        return im.rotate(5, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)
    if kind == "dark":
        return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(0.45)).enhance(0.8)
    if kind == "noise":
        rng = np.random.RandomState(seed)
        arr = np.asarray(im).astype(np.float32) + rng.normal(0, 25, (im.height, im.width, 1))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=12)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(kind)


def _run(system_fn, images: dict, gold: dict, masks) -> dict:
    from app.extractor import RunInfo  # noqa: F401  (documented return type)
    results = []
    for stem, path in sorted(images.items()):
        pred, info = system_fn(str(path))
        results.append({"file": stem, "pred": pred, "info": info})
    r = score_system(results, gold, None, masks)
    return {k: r[k] for k in ("n", "schema_valid_rate", "macro_field_accuracy", "field_accuracy", "line_item_f1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--systems", nargs="+", default=["ocr_rules"])
    ap.add_argument("--kinds", nargs="+", default=KINDS)
    ap.add_argument("--out", default="results/noisy_cord.json")
    a = ap.parse_args()
    from app.extractor import SYSTEMS

    gold = load_gold(a.labels)
    masks = load_masks(a.meta) if a.meta else None
    src = {p.stem: p for p in Path(a.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}}
    stems = sorted(set(gold) & set(src))
    if a.split:
        stems = [s for s in stems if assign_split(s) == a.split]
    if a.limit:
        stems = stems[:a.limit]
    report = {"n_receipts": len(stems), "split": a.split, "conditions": {}}
    with tempfile.TemporaryDirectory() as tmp:
        sets = {"clean": {s: src[s] for s in stems}}
        for kind in a.kinds:
            d = Path(tmp) / kind
            d.mkdir()
            for i, s in enumerate(stems):
                make_noisy(Image.open(src[s]), kind, seed=i).save(d / f"{s}.png")
            sets[kind] = {s: d / f"{s}.png" for s in stems}
        for cond, images in sets.items():
            report["conditions"][cond] = {}
            for name in a.systems:
                report["conditions"][cond][name] = _run(SYSTEMS[name], images, gold, masks)
                m = report["conditions"][cond][name]
                print(f"{cond:7s} {name:10s} valid {m['schema_valid_rate']:.2f}  macro {m['macro_field_accuracy']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
