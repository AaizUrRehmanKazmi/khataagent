"""ocr_rules baseline: the formats real receipts use (rupiah separators, dates, receipt numbers,
label variants, POS defaults, noisy first lines). Texts marked 'real OCR' are tesseract output
of CORD receipts."""
from datetime import date
from decimal import Decimal, InvalidOperation

import pytest

from app.extractor import _num, parse_date, parse_rules

REAL_0000 = """901016 -TICKET CP

2 60,000 £0,000
TOTAL DIS? $ “0,000

TAX 5.455

subtotal 000

TOTAL caty 2.00 60,000

= EDC CINB NIAGA No: xx7730 60.000
"""

REAL_0005 = """TRAD KY TOAST CARTE
ITEMS 1.00

SUBTTL
PB-1 10%
TOTAL
CASH

28.182

28.182

2.818
31.000
31.000
"""

INVOICE = """~~ #9 ||
Al Madina Traders
Invoice No: AT-2041
Date: 12/11/2026
Bill To: Ali Hardware
Sub Total 2,000.00
GST 360.00
Grand Total 2,360.00
"""


@pytest.mark.parametrize("raw,expected", [
    ("60,000", "60000"), ("60.000", "60000"), ("5.455", "5455"), ("1.346.000", "1346000"),
    ("1,180.00", "1180.00"), ("1.180,00", "1180.00"), ("12.50", "12.50"), ("750", "750"), ("28.182.", "28182"),
])
def test_amounts_with_either_separator(raw, expected):
    assert _num(raw) == Decimal(expected)


def test_text_that_is_not_a_number_raises():
    with pytest.raises(InvalidOperation):
        _num("abc")


@pytest.mark.parametrize("text,expected", [
    ("Date: 2026-10-01", date(2026, 10, 1)),
    ("12/11/26", date(2026, 11, 12)),
    ("12-11-2026", date(2026, 11, 12)),
    ("05-Mar-26", date(2026, 3, 5)),
    ("12 Jan 2026", date(2026, 1, 12)),
    ("31.12.25 14:02", date(2025, 12, 31)),
    ("no date here", None),
    ("99/99/26", None),
])
def test_date_formats_are_read_day_first(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Invoice No: AT-2041", "AT-2041"), ("Receipt No. 4521", "4521"), ("Order #1234", "1234"),
    ("Invoice # A-17", "A-17"), ("Bill No: B/22/9", "B/22/9"), ("nothing here", ""),
])
def test_receipt_and_order_numbers(text, expected):
    assert parse_rules(text + "\nTotal 100").invoice_no == expected


def test_named_invoice_is_read_in_full_and_noisy_first_line_is_skipped():
    inv = parse_rules(INVOICE)
    assert inv.supplier.name == "Al Madina Traders" and inv.customer.name == "Ali Hardware"
    assert inv.invoice_no == "AT-2041" and inv.issue_date == date(2026, 11, 12)
    assert (inv.subtotal, inv.tax, inv.total) == (Decimal("2000.00"), Decimal("360.00"), Decimal("2360.00"))
    assert inv.due_date is None                                     # a named customer: no walk-in default


def test_pos_receipt_defaults_to_walk_in_with_due_date_on_issue_date():
    inv = parse_rules("Corner Shop\nDate: 05-Mar-26\nTotal 1,500")
    assert inv.customer.name == "Walk-in Customer" and inv.issue_date == date(2026, 3, 5)
    assert inv.due_date == inv.issue_date


def test_real_ocr_total_line_with_garbled_qty_word():
    inv = parse_rules(REAL_0000)
    assert inv.total == Decimal("60000") and inv.tax == Decimal("5455")
    assert inv.subtotal == Decimal("54545")                          # OCR gave 000, so total - tax


def test_real_ocr_labels_and_amounts_in_separate_blocks():
    inv = parse_rules(REAL_0005)
    assert inv.supplier.name == "TRAD KY TOAST CARTE"
    assert (inv.subtotal, inv.tax, inv.total) == (Decimal("28182"), Decimal("2818"), Decimal("31000"))


@pytest.mark.parametrize("label", ["Subtotal", "SUBTOTAL", "Sub-Total", "Sub Total", "SUBTTL", "subtotal:"])
def test_subtotal_label_variants(label):
    assert parse_rules(f"Shop\n{label} 9,000\nTotal 9,900").subtotal == Decimal("9000")


def test_total_qty_line_is_not_taken_as_the_total():
    assert parse_rules("Shop\nTotal Qty 3\nTotal 4,500").total == Decimal("4500")


def test_percent_is_not_an_amount():
    inv = parse_rules("Shop\nPB-1 10% 2.818\nTotal 31.000")
    assert inv.tax == Decimal("2818")


def test_simple_item_lines_become_line_items():
    inv = parse_rules("Shop\nNasi Campur 2 40.000\nEs Teh 5.000\nTotal 45.000")
    assert [(li.description, li.qty, li.amount) for li in inv.line_items] == [
        ("Nasi Campur", Decimal("2"), Decimal("40000")), ("Es Teh", Decimal("1"), Decimal("5000"))]
    assert inv.line_items[0].unit_price == Decimal("20000.00")


def test_total_and_tax_lines_are_not_line_items():
    inv = parse_rules("Shop\nSubtotal 45.000\nTax 4.500\nCash 50.000\nTotal 49.500")
    assert inv.line_items == []


def test_empty_text_returns_an_invoice_for_validation_to_reject_not_a_crash():
    inv = parse_rules("")
    assert inv.total == Decimal("0") and inv.issue_date == date(1970, 1, 1)
