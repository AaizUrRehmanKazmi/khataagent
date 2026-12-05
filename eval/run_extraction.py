"""Run extraction systems on held-out invoices and write a results JSON.

Usage:
  python -m eval.run_extraction --images data/images --labels data/test/labels \
      --systems vlm ocr_llm ocr_rules --out results/extraction.json

CORD receipts label only some fields. Score only those, per receipt:
  python -m eval.run_extraction --images data/cord/images --labels data/cord/labels \
      --meta data/cord/meta --out results/extraction_cord.json
or for every file the same way: --fields subtotal tax total line_items
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.extractor import SYSTEMS
from eval.metrics import load_gold, load_masks, score_system
from eval.split import assign_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--systems", nargs="+", default=["vlm", "ocr_llm", "ocr_rules"])
    ap.add_argument("--meta", default=None,
                    help="meta dir from eval.convert_cord: score only the fields each receipt labels")
    ap.add_argument("--fields", nargs="+", default=None,
                    help="score only these fields for every file (e.g. subtotal tax total line_items)")
    ap.add_argument("--split", choices=["dev", "test"], default=None,
                    help="only the receipts the fixed split (eval/split.py) puts in dev or test; "
                         "tune on dev, report on test")
    ap.add_argument("--preds-dir", default=None,
                    help="also write each system's extracted invoices here (<dir>/<system>/<stem>.json) "
                         "for eval.validation_catch")
    ap.add_argument("--out", default="results/extraction.json")
    a = ap.parse_args()

    gold = load_gold(a.labels)
    images = {p.stem: p for p in Path(a.images).iterdir()
              if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}}
    stems = sorted(set(gold) & set(images))
    if a.split:
        stems = [s for s in stems if assign_split(s) == a.split]
    if len(stems) < 50:
        print(f"WARNING: only {len(stems)} labelled test invoices; rubric D1 needs >= 50")

    masks = load_masks(a.meta) if a.meta else None
    report = {}
    for name in a.systems:
        fn = SYSTEMS[name]
        results = []
        for s in stems:
            pred, info = fn(str(images[s]))
            results.append({"file": s, "pred": pred, "info": info})
            print(f"{name} {s} {'ok' if pred else 'FAIL'} {info.latency_s:.1f}s")
        report[name] = score_system(results, gold, a.fields, masks)
        if a.preds_dir:
            d = Path(a.preds_dir) / name
            d.mkdir(parents=True, exist_ok=True)
            for r in results:
                body = r["pred"].model_dump_json(indent=2) if r["pred"] else json.dumps({"error": r["info"].error})
                (d / f"{r['file']}.json").write_text(body)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))
    for name, r in report.items():
        print(name, {k: round(v, 3) if isinstance(v, float) else v
                     for k, v in r.items() if k in ("schema_valid_rate", "macro_field_accuracy",
                                                    "line_item_f1", "latency_p50_s",
                                                    "cost_per_invoice_usd")})


if __name__ == "__main__":
    main()
