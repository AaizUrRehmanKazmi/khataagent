"""Datasets without supplier/customer/date (CORD) must not fail the schema when a model
correctly answers null, but only when the evaluation switch is on."""
import json

import pytest

from app import extractor

NULLS = json.dumps({"supplier": None, "customer": None, "invoice_no": None, "issue_date": None,
                    "line_items": [{"description": "Rice", "qty": "1", "unit_price": "100", "amount": "100"}],
                    "subtotal": "100", "tax": "0", "total": "100", "currency": "IDR"})


def test_null_parties_fail_the_schema_by_default(monkeypatch):
    monkeypatch.delenv("KHATA_EVAL_FILL_ABSENT", raising=False)   # a shell may have it exported
    with pytest.raises(Exception):
        extractor._to_invoice(NULLS)


def test_eval_switch_fills_placeholders_and_keeps_amounts(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    inv = extractor._to_invoice(NULLS)
    assert inv.supplier.name == "UNKNOWN" and inv.invoice_no == "UNKNOWN"
    assert str(inv.issue_date) == "1970-01-01" and str(inv.total) == "100"


def test_eval_switch_never_overwrites_real_values(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    d = json.loads(NULLS)
    d.update(supplier={"name": "Toko A"}, invoice_no="X1", issue_date="2026-01-02")
    inv = extractor._to_invoice(json.dumps(d))
    assert inv.supplier.name == "Toko A" and inv.invoice_no == "X1" and str(inv.issue_date) == "2026-01-02"


def test_local_provider_reports_zero_cost(monkeypatch):
    import importlib
    from eval import metrics
    monkeypatch.setenv("KHATA_LLM_PROVIDER", "ollama")
    m = importlib.reload(metrics)
    assert m.PRICE_IN_PER_M == 0.0 and m.PRICE_OUT_PER_M == 0.0
    monkeypatch.delenv("KHATA_LLM_PROVIDER")
    m = importlib.reload(metrics)
    assert m.PRICE_IN_PER_M == 3.0
