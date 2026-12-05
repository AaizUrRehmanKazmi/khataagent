"""Is an extracted amount actually printed on the document? (deterministic, no model)

The consistency validators miss self-consistent mistakes, e.g. a model that copies the wrong
number as the total. A cheap extra check: the extracted total must appear as a number in the
OCR text of the document. A total the model made up, or took from an unreadable image, will not.

  grounded(value, text)   True if `value` appears among the numbers printed in `text`
  grounding_report(...)   among wrong totals, how many are not in the text (caught), and among
                          correct totals how many are not in the text (false alarms)

Limit: it needs readable OCR text. If OCR returned almost nothing, the check cannot tell right
from wrong; those documents are reported separately as `unreadable`, never as passes.

Usage (after eval.run_extraction --preds-dir results/preds):
  python -m eval.grounding_check --preds results/preds/ocr_llm --images data/cord/images \
      --labels data/cord/labels --meta data/cord/meta
"""
from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from eval.metrics import field_values, load_gold, load_masks
from eval.validation_catch import load_preds

MIN_NUMBERS = 3          # fewer numbers than this in the OCR text: treat the document as unreadable


def numbers_in_text(text: str) -> set[Decimal]:
    """Every way a printed number token can be read: grouping separators ('.' or ',') or decimals."""
    out: set[Decimal] = set()
    for tok in re.findall(r"\d[\d.,]*\d|\d", text or ""):
        for cand in (re.sub(r"[.,]", "", tok), tok.replace(",", ""), tok.replace(".", "").replace(",", ".")):
            try:
                out.add(Decimal(cand))
            except InvalidOperation:
                pass
    return out


def grounded(value: Decimal, text: str) -> bool:
    return value in numbers_in_text(text)


def grounding_report(preds: dict, gold: dict, ocr, masks: dict | None = None) -> dict:
    """ocr: callable stem -> OCR text. Checks the total, the amount the ledger depends on."""
    wrong = caught = right = false_alarm = unreadable = failed = 0
    missed = []
    for stem, g in gold.items():
        if stem not in preds:
            continue
        pred = preds[stem]
        if pred is None:
            failed += 1
            continue
        if masks is not None and "total" not in masks.get(stem, {"total"}):
            continue
        text = ocr(stem)
        if len(numbers_in_text(text)) < MIN_NUMBERS:
            unreadable += 1
            continue
        is_wrong = field_values(pred)["total"] != field_values(g)["total"]
        in_text = grounded(pred.total, text)
        if is_wrong:
            wrong += 1
            if in_text:
                missed.append(stem)
            else:
                caught += 1
        else:
            right += 1
            false_alarm += not in_text
    return {
        "failed_queued": failed, "unreadable_ocr": unreadable, "checked": wrong + right,
        "wrong_totals": wrong, "wrong_not_in_text": caught,
        "catch_rate": caught / wrong if wrong else None,
        "wrong_but_in_text": len(missed),
        "correct_totals": right, "correct_not_in_text": false_alarm,
        "false_alarm_rate": false_alarm / right if right else None,
        "wrong_but_in_text_files": missed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from app.extractor import ocr_text
    images = {p.stem: p for p in Path(a.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}}
    rep = grounding_report(load_preds(a.preds), load_gold(a.labels), lambda s: ocr_text(str(images[s])),
                           load_masks(a.meta) if a.meta else None)
    text = json.dumps(rep, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
