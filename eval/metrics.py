"""Evaluation metrics for rubric D1-D5: field-level accuracy, schema-valid rate,
latency p50/p95, cost per invoice, failure rate. Labels live in eval/labels/*.json.
"""
from __future__ import annotations

import json
import os
import statistics
from decimal import Decimal
from pathlib import Path

from app.schemas import ExtractedInvoice

FIELDS = ["supplier", "customer", "invoice_no", "issue_date", "due_date", "subtotal", "tax", "total"]

# USD per million tokens; set to your provider's current pricing before reporting cost.
# A local Ollama model has no per-token price, so its cost is reported as 0.
_LOCAL = os.getenv("KHATA_LLM_PROVIDER", "").lower() == "ollama"
PRICE_IN_PER_M = 0.0 if _LOCAL else 3.0
PRICE_OUT_PER_M = 0.0 if _LOCAL else 15.0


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


def score_system(results: list[dict], gold: dict[str, ExtractedInvoice],
                 fields: list[str] | None = None, masks: dict[str, set[str]] | None = None) -> dict:
    """results: [{file, pred (ExtractedInvoice|None), info (RunInfo)}].

    Only fields that really appear on a document may be scored. `fields` limits scoring to
    those fields for every file; `masks` ({file: fields labelled}) limits it per file. A field is
    scored for a file only if it passes both. 'line_items' controls line-item F1. Failed or
    invalid outputs count as wrong on every field that is scored for their file.
    """
    n = len(results)
    allowed = set(FIELDS) | {"line_items"} if fields is None else set(fields)
    per_field = {f: 0 for f in FIELDS}
    denom = {f: 0 for f in FIELDS}
    li_f1, lat, cost = [], [], []
    valid = 0
    failures = []
    for r in results:
        pred, info, g = r["pred"], r["info"], gold[r["file"]]
        present = allowed if masks is None else allowed & masks.get(r["file"], allowed)
        scored = [f for f in FIELDS if f in present]
        lat.append(info.latency_s)
        cost.append(info.input_tokens / 1e6 * PRICE_IN_PER_M + info.output_tokens / 1e6 * PRICE_OUT_PER_M)
        for f in scored:
            denom[f] += 1
        if pred is None:
            failures.append({"file": r["file"], "cause": "schema_invalid_or_api_error", "detail": info.error})
            if "line_items" in present:
                li_f1.append(0.0)
            continue
        valid += 1
        pv, gv = field_values(pred), field_values(g)
        wrong = [f for f in scored if pv[f] != gv[f]]
        for f in scored:
            per_field[f] += pv[f] == gv[f]
        for f in wrong:
            failures.append({"file": r["file"], "cause": f"wrong_{f}", "pred": str(pv[f]), "gold": str(gv[f])})
        if "line_items" in present:
            li_f1.append(line_item_f1(pred, g))
    lat_sorted = sorted(lat)
    p95 = lat_sorted[min(n - 1, int(0.95 * n))] if n else 0.0
    return {
        "n": n,
        "schema_valid_rate": valid / n if n else 0.0,
        "fields_scored": [f for f in FIELDS if denom[f]],
        "field_n": {f: denom[f] for f in FIELDS if denom[f]},
        "field_accuracy": {f: per_field[f] / denom[f] for f in FIELDS if denom[f]},
        "macro_field_accuracy": sum(per_field.values()) / sum(denom.values()) if sum(denom.values()) else 0.0,
        "line_item_f1": statistics.mean(li_f1) if li_f1 else 0.0,
        "latency_p50_s": statistics.median(lat) if lat else 0.0,
        "latency_p95_s": p95,
        "cost_per_invoice_usd": statistics.mean(cost) if cost else 0.0,
        "failures": failures,
    }


def load_masks(meta_dir: str) -> dict[str, set[str]]:
    """meta/<stem>.json written by eval.convert_cord: which fields a document really labels."""
    return {p.stem: set(json.loads(p.read_text()).get("fields_present", []))
            for p in sorted(Path(meta_dir).glob("*.json"))}


def load_gold(label_dir: str) -> dict[str, ExtractedInvoice]:
    out = {}
    for p in sorted(Path(label_dir).glob("*.json")):
        out[p.stem] = ExtractedInvoice.model_validate(json.loads(p.read_text()))
    return out
