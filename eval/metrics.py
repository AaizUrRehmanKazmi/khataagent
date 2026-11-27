"""Evaluation metrics for rubric D1-D5: field-level accuracy, schema-valid rate,
latency p50/p95, cost per invoice, failure rate. Labels live in eval/labels/*.json.
"""
from __future__ import annotations

import json
import statistics
from decimal import Decimal
from pathlib import Path

from app.schemas import ExtractedInvoice

FIELDS = ["supplier", "customer", "invoice_no", "issue_date", "due_date", "subtotal", "tax", "total"]

# USD per million tokens; set to your provider's current pricing before reporting cost.
PRICE_IN_PER_M = 3.0
PRICE_OUT_PER_M = 15.0


def _norm(v):
    if isinstance(v, str):
        return " ".join(v.lower().split())
    if isinstance(v, Decimal):
        return v.quantize(Decimal("0.01"))
    return v


def field_values(inv: ExtractedInvoice) -> dict:
    return {"supplier": _norm(inv.supplier.name), "customer": _norm(inv.customer.name),
            "invoice_no": _norm(inv.invoice_no), "issue_date": inv.issue_date, "due_date": inv.due_date,
            "subtotal": _norm(inv.subtotal), "tax": _norm(inv.tax), "total": _norm(inv.total)}


def line_item_f1(pred: ExtractedInvoice, gold: ExtractedInvoice) -> float:
    key = lambda li: (_norm(li.description), _norm(li.amount))
    p, g = [key(x) for x in pred.line_items], [key(x) for x in gold.line_items]
    if not p and not g:
        return 1.0
    tp = 0
    pool = list(g)
    for x in p:
        if x in pool:
            pool.remove(x)
            tp += 1
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def score_system(results: list[dict], gold: dict[str, ExtractedInvoice]) -> dict:
    """results: [{file, pred (ExtractedInvoice|None), info (RunInfo)}]."""
    n = len(results)
    per_field = {f: 0 for f in FIELDS}
    li_f1, lat, cost = [], [], []
    valid = 0
    failures = []
    for r in results:
        pred, info, g = r["pred"], r["info"], gold[r["file"]]
        lat.append(info.latency_s)
        cost.append(info.input_tokens / 1e6 * PRICE_IN_PER_M + info.output_tokens / 1e6 * PRICE_OUT_PER_M)
        if pred is None:
            failures.append({"file": r["file"], "cause": "schema_invalid_or_api_error", "detail": info.error})
            li_f1.append(0.0)
            continue
        valid += 1
        pv, gv = field_values(pred), field_values(g)
        wrong = [f for f in FIELDS if pv[f] != gv[f]]
        for f in FIELDS:
            per_field[f] += pv[f] == gv[f]
        for f in wrong:
            failures.append({"file": r["file"], "cause": f"wrong_{f}", "pred": str(pv[f]), "gold": str(gv[f])})
        li_f1.append(line_item_f1(pred, g))
    lat_sorted = sorted(lat)
    p95 = lat_sorted[min(n - 1, int(0.95 * n))] if n else 0.0
    return {
        "n": n,
        "schema_valid_rate": valid / n if n else 0.0,
        "field_accuracy": {f: per_field[f] / n for f in FIELDS},
        "macro_field_accuracy": sum(per_field.values()) / (n * len(FIELDS)) if n else 0.0,
        "line_item_f1": statistics.mean(li_f1) if li_f1 else 0.0,
        "latency_p50_s": statistics.median(lat) if lat else 0.0,
        "latency_p95_s": p95,
        "cost_per_invoice_usd": statistics.mean(cost) if cost else 0.0,
        "failures": failures,
    }


def load_gold(label_dir: str) -> dict[str, ExtractedInvoice]:
    out = {}
    for p in sorted(Path(label_dir).glob("*.json")):
        out[p.stem] = ExtractedInvoice.model_validate(json.loads(p.read_text()))
    return out
