from decimal import Decimal

from app.schemas import ExtractedInvoice
from eval.grounding_check import grounded, grounding_report, numbers_in_text


def inv(total):
    return ExtractedInvoice.model_validate({
        "supplier": {"name": "S"}, "customer": {"name": "C"}, "invoice_no": "1", "issue_date": "2026-01-01",
        "line_items": [], "subtotal": total, "tax": "0", "total": total})


TEXT = "Nasi 40.000\nEs Teh 5,000\nSUBTOTAL 45,000\nTAX 4.500\nTOTAL 49.500\nCASH 50.000"


def test_numbers_are_read_with_either_separator_style():
    n = numbers_in_text(TEXT)
    assert {Decimal(40000), Decimal(5000), Decimal(49500), Decimal(4500)} <= n


def test_decimals_are_read_too():
    assert grounded(Decimal("12.50"), "total 12.50") and grounded(Decimal("12.50"), "total 12,50")


def test_value_not_on_the_page_is_not_grounded():
    assert not grounded(Decimal(91000), TEXT)


def test_report_counts_caught_missed_false_alarm_unreadable_failed():
    gold = {k: inv("49500") for k in ["right", "wrong_made_up", "wrong_in_text", "unread", "failed", "right_unseen"]}
    preds = {"right": inv("49500"), "wrong_made_up": inv("91000"), "wrong_in_text": inv("45000"),
             "unread": inv("1"), "failed": None, "right_unseen": inv("49500")}
    texts = {"right": TEXT, "wrong_made_up": TEXT, "wrong_in_text": TEXT, "unread": "xx", "failed": TEXT,
             "right_unseen": "a 1\nb 2\nc 3"}                  # readable enough, but total not printed
    r = grounding_report(preds, gold, lambda s: texts[s])
    assert (r["failed_queued"], r["unreadable_ocr"], r["checked"]) == (1, 1, 4)
    assert (r["wrong_totals"], r["wrong_not_in_text"], r["wrong_but_in_text"]) == (2, 1, 1)
    assert r["catch_rate"] == 0.5 and r["wrong_but_in_text_files"] == ["wrong_in_text"]
    assert (r["correct_totals"], r["correct_not_in_text"], r["false_alarm_rate"]) == (2, 1, 0.5)


def test_masks_skip_documents_without_a_labelled_total():
    gold = {"x": inv("100")}
    r = grounding_report({"x": inv("999")}, gold, lambda s: TEXT, masks={"x": {"subtotal"}})
    assert r["checked"] == 0 and r["catch_rate"] is None


def test_empty_input_gives_none_not_a_crash():
    r = grounding_report({}, {}, lambda s: "")
    assert r["catch_rate"] is None and r["false_alarm_rate"] is None
