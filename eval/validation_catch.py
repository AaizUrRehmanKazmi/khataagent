"""How often do the deterministic validators stop a wrong extraction? (rubric D1/D6 evidence)

A wrong money field (subtotal, tax or total) is only harmful if it reaches the ledger. The
product sends any invoice that fails app.validators to the review queue, so this measures,
per extraction system:

  catch_rate           wrong-amount invoices the validators flagged / all wrong-amount invoices
  silently_accepted    wrong-amount invoices that PASS validation (the dangerous ones)
  false_alarm_rate     correct invoices that were flagged anyway (extra review work)
  failed_queued        outputs that were not valid JSON/schema: queued, never in the ledger

Limit, stated honestly: the checks test internal consistency (lines sum to subtotal,
subtotal + tax = total). A model that is wrong in a self-consistent way passes them; that is
what the human review step and the printed document are for.

Usage:
  python -m eval.run_extraction ... --preds-dir results/preds
  python -m eval.validation_catch --preds results/preds/ocr_llm --labels data/cord/labels \
      --meta data/cord/meta --out results/validation_catch_ocr_llm.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from app.schemas import ExtractedInvoice
from app.validators import validate_invoice
from eval.metrics import field_values, load_gold, load_masks

MONEY = ("subtotal", "tax", "total")
# Only the arithmetic rules count here. Rules about identity fields (empty invoice number or
# customer, dates) say nothing about wrong amounts, and datasets such as CORD do not have those
# fields at all, so counting them would flag every receipt.
MONEY_RULES = {"line_amount", "subtotal", "total", "negative"}


def load_preds(pred_dir: str | Path) -> dict[str, ExtractedInvoice | None]:
    out = {}
    for p in sorted(Path(pred_dir).glob("*.json")):
        data = json.loads(p.read_text())
        out[p.stem] = None if "error" in data and "total" not in data else ExtractedInvoice.model_validate(data)
    return out


def catch_report(preds: dict, gold: dict, masks: dict | None = None, today: date | None = None) -> dict:
    n = failed = correct = wrong = caught = false_alarm = 0
    rules = Counter()
    missed_files = []
    for stem, g in gold.items():
        if stem not in preds:
            continue
        n += 1
        pred = preds[stem]
        if pred is None:
            failed += 1
            continue
        scored = [f for f in MONEY if masks is None or f in masks.get(stem, set(MONEY))]
        pv, gv = field_values(pred), field_values(g)
        is_wrong = any(pv[f] != gv[f] for f in scored)
        result = validate_invoice(pred, today)
        hits = {i.rule for i in result.issues} & MONEY_RULES
        flagged = bool(hits)
        if is_wrong:
            wrong += 1
            if flagged:
                caught += 1
                rules.update(hits)
            else:
                missed_files.append(stem)
        else:
            correct += 1
            false_alarm += flagged
    extracted = correct + wrong
    return {
        "n": n, "failed_queued": failed, "extracted": extracted,
        "correct_amounts": correct, "wrong_amounts": wrong,
        "wrong_caught": caught, "silently_accepted": wrong - caught,
        "catch_rate": caught / wrong if wrong else None,
        "silently_accepted_rate": (wrong - caught) / extracted if extracted else None,
        "correct_flagged": false_alarm,
        "false_alarm_rate": false_alarm / correct if correct else None,
        "rules_that_caught": dict(rules), "silently_accepted_files": missed_files,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="dir written by eval.run_extraction --preds-dir")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = catch_report(load_preds(a.preds), load_gold(a.labels), load_masks(a.meta) if a.meta else None)
    text = json.dumps(rep, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
