import json
from datetime import date

from app.schemas import ExtractedInvoice
from eval.validation_catch import catch_report, load_preds


def inv(sub="100", tax="10", total="110", items=True, **kw):
    d = {"supplier": {"name": "S"}, "customer": {"name": "C"}, "invoice_no": "1", "issue_date": "2026-01-01",
         "line_items": [{"description": "a", "qty": "1", "unit_price": "100", "amount": "100"}] if items else [],
         "subtotal": sub, "tax": tax, "total": total}
    d.update(kw)
    return ExtractedInvoice.model_validate(d)


GOLD = {"ok": inv(), "inconsistent": inv(), "consistent_wrong": inv(), "failed": inv(), "also_ok": inv()}


def test_counts_caught_missed_false_alarm_and_failed():
    preds = {
        "ok": inv(),                                           # right, passes
        "inconsistent": inv(total="999"),                      # wrong and subtotal+tax != total -> caught
        "consistent_wrong": inv(sub="90", tax="10", total="100", items=False),   # wrong, self-consistent -> missed
        "failed": None,                                        # queued
        "also_ok": inv(),
    }
    r = catch_report(preds, GOLD, today=date(2026, 12, 4))
    assert (r["n"], r["failed_queued"], r["extracted"]) == (5, 1, 4)
    assert (r["correct_amounts"], r["wrong_amounts"], r["wrong_caught"]) == (2, 2, 1)
    assert r["catch_rate"] == 0.5 and r["silently_accepted"] == 1
    assert r["silently_accepted_files"] == ["consistent_wrong"] and "total" in r["rules_that_caught"]
    assert r["false_alarm_rate"] == 0.0


def test_a_correct_invoice_that_fails_a_rule_counts_as_false_alarm():
    gold = {"x": inv(total="105")}                    # gold itself is inconsistent (e.g. rounding on the receipt)
    r = catch_report({"x": inv(total="105")}, gold)
    assert r["correct_amounts"] == 1 and r["correct_flagged"] == 1 and r["false_alarm_rate"] == 1.0


def test_masks_limit_which_money_fields_count():
    g = {"x": inv()}
    p = {"x": inv(tax="0", total="100", sub="100")}   # tax and total differ from gold
    assert catch_report(p, g, masks={"x": {"subtotal"}})["wrong_amounts"] == 0
    assert catch_report(p, g, masks={"x": {"total"}})["wrong_amounts"] == 1


def test_empty_denominators_give_none_not_a_crash():
    r = catch_report({}, {})
    assert r["catch_rate"] is None and r["false_alarm_rate"] is None


def test_load_preds_reads_invoices_and_error_files(tmp_path):
    (tmp_path / "a.json").write_text(inv().model_dump_json())
    (tmp_path / "b.json").write_text(json.dumps({"error": "bad json"}))
    p = load_preds(tmp_path)
    assert p["a"].total == inv().total and p["b"] is None


def test_run_extraction_can_dump_predictions(tmp_path, monkeypatch):
    from PIL import Image
    from app.extractor import RunInfo
    from eval import run_extraction
    img, lab = tmp_path / "images", tmp_path / "labels"
    img.mkdir(); lab.mkdir()
    Image.new("RGB", (10, 10)).save(img / "a.png")
    (lab / "a.json").write_text(inv().model_dump_json())
    monkeypatch.setitem(run_extraction.SYSTEMS, "fake", lambda p: (inv(), RunInfo("fake")))
    monkeypatch.setattr("sys.argv", ["x", "--images", str(img), "--labels", str(lab), "--systems", "fake",
                                     "--preds-dir", str(tmp_path / "p"), "--out", str(tmp_path / "o.json")])
    run_extraction.main()
    assert load_preds(tmp_path / "p" / "fake")["a"].total == inv().total


def test_identity_rules_do_not_count_as_catching_a_wrong_amount():
    g = {"x": inv()}
    p = {"x": inv(tax="5", total="105", invoice_no=" ")}     # wrong tax, consistent; empty invoice number
    r = catch_report(p, g)
    assert r["wrong_amounts"] == 1 and r["wrong_caught"] == 0 and r["rules_that_caught"] == {}
    ok = catch_report({"x": inv(invoice_no=" ")}, g)          # right amounts, empty number: not a false alarm
    assert ok["correct_flagged"] == 0
