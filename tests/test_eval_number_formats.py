import json

import pytest

from app import extractor


@pytest.mark.parametrize("raw,want", [
    ("13,600", "13600"), ("1.346.000", "1346000"), ("Rp 60.000", "60000"), ("IDR 5,455", "5455"),
    ("1.346.000,50", "1346000.50"), ("5,50", "5.50"), ("12.5", "12.5"), ("7", "7"),
    ("abc", "abc"), ("", ""), (None, None), (12, 12),
])
def test_clean_number(raw, want):
    assert extractor._clean_number(raw) == want


def _body(**over):
    d = {"supplier": None, "customer": None, "invoice_no": None, "issue_date": None,
         "line_items": [{"description": "Rice", "qty": "2", "unit_price": "25,000", "amount": "50,000"}],
         "subtotal": "50,000", "tax": "5,000", "total": "55,000", "currency": "IDR"}
    d.update(over)
    return json.dumps(d)


def test_separated_amounts_parse_in_eval_mode(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    inv = extractor._to_invoice(_body())
    assert (str(inv.subtotal), str(inv.tax), str(inv.total)) == ("50000", "5000", "55000")
    assert str(inv.line_items[0].unit_price) == "25000" and str(inv.line_items[0].amount) == "50000"


def test_null_description_gets_a_placeholder_in_eval_mode(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    items = [{"description": None, "qty": "1", "unit_price": "10", "amount": "10"}]
    assert extractor._to_invoice(_body(line_items=items)).line_items[0].description == "UNKNOWN"


def test_production_path_still_rejects_formatted_amounts(monkeypatch):
    monkeypatch.delenv("KHATA_EVAL_FILL_ABSENT", raising=False)
    with pytest.raises(Exception):
        extractor._to_invoice(_body(supplier={"name": "S"}, customer={"name": "C"},
                                    invoice_no="1", issue_date="2026-01-01"))


def test_garbage_amount_still_fails_even_in_eval_mode(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    with pytest.raises(Exception):
        extractor._to_invoice(_body(total="about fifty"))
