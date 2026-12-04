"""CORD label parsing and field-masked scoring (extraction evaluation)."""
import json
from decimal import Decimal

from app.extractor import RunInfo
from app.schemas import ExtractedInvoice
from eval.convert_cord import _parse_decimal, _parse_qty, cord_to_invoice, fields_present
from eval.metrics import load_masks, score_system

GT = {
    "menu": [{"nm": "Nasi Campur", "cnt": "2", "price": "40.000"},
             {"nm": "Es Teh", "cnt": "1", "unitprice": "5.000", "price": "5.000"}],
    "sub_total": {"subtotal_price": "45.000", "tax_price": "4.500"},
    "total": {"total_price": "49.500"},
}


def test_rupiah_amounts_use_dot_and_comma_as_thousands_separators():
    assert _parse_decimal("60.000") == Decimal("60000")      # was read as 60 before the fix
    assert _parse_decimal("60,000") == Decimal("60000")
    assert _parse_decimal("5.455") == Decimal("5455")
    assert _parse_decimal("Rp 1.346.000") == Decimal("1346000")
    assert _parse_decimal("-60.000") == Decimal("0")         # discount lines are not amounts
    assert _parse_decimal("") == Decimal("0") and _parse_decimal(None) == Decimal("0")


def test_quantities_keep_small_decimals():
    assert _parse_qty("2") == Decimal("2") and _parse_qty("2x") == Decimal("2")
    assert _parse_qty("1.5") == Decimal("1.5")
    assert _parse_qty(None) == Decimal("0")


def test_converted_label_has_real_rupiah_values():
    inv = cord_to_invoice(GT, "cord_test_0001")
    assert inv.total == Decimal("49500") and inv.subtotal == Decimal("45000") and inv.tax == Decimal("4500")
    assert inv.line_items[0].amount == Decimal("40000") and inv.line_items[0].unit_price == Decimal("20000.00")


def test_fields_present_lists_only_what_the_receipt_labels():
    assert set(fields_present(GT)) == {"line_items", "subtotal", "tax", "total"}
    only_total = {"menu": {"nm": "Kopi", "cnt": "1", "price": "20.000"}, "total": {"total_price": "20.000"}}
    assert set(fields_present(only_total)) == {"line_items", "total"}     # subtotal and tax were defaults
    assert fields_present({}) == []


def _inv(total="49500", supplier="x", desc="Nasi Campur"):
    label = json.loads(cord_to_invoice(GT, "cord_test_0001").model_dump_json())
    label.update(total=total)
    label["supplier"] = {"name": supplier}
    label["line_items"][0]["description"] = desc
    return ExtractedInvoice.model_validate(label)


def _run(file, pred):
    return {"file": file, "pred": pred, "info": RunInfo("ocr_rules", latency_s=0.1, error="bad" if pred is None else None)}


def test_placeholder_fields_are_not_scored_when_a_field_list_is_given():
    gold = {"a": _inv(supplier="CORD Merchant")}
    r = score_system([_run("a", _inv(supplier="Real Shop"))], gold, fields=["subtotal", "tax", "total", "line_items"])
    assert "supplier" not in r["field_accuracy"] and r["field_accuracy"]["total"] == 1.0
    assert r["macro_field_accuracy"] == 1.0 and r["line_item_f1"] == 1.0
    assert not [f for f in r["failures"] if f["cause"] == "wrong_supplier"]


def test_per_file_masks_score_only_fields_each_receipt_labels():
    gold = {"a": _inv(), "b": _inv()}
    masks = {"a": {"total", "line_items"}, "b": {"total", "tax", "line_items"}}
    r = score_system([_run("a", _inv()), _run("b", _inv())], gold, masks=masks)
    assert r["field_n"] == {"tax": 1, "total": 2}


def test_failed_output_counts_as_wrong_on_every_scored_field():
    gold = {"a": _inv(), "b": _inv()}
    r = score_system([_run("a", _inv()), _run("b", None)], gold, fields=["total", "line_items"])
    assert r["field_accuracy"]["total"] == 0.5 and r["field_n"]["total"] == 2
    assert r["schema_valid_rate"] == 0.5 and r["line_item_f1"] == 0.5
    assert [f["cause"] for f in r["failures"]] == ["schema_invalid_or_api_error"]


def test_scoring_all_fields_is_unchanged_for_fully_labelled_data():
    gold = {"a": _inv(supplier="Shop")}
    r = score_system([_run("a", _inv(total="1", supplier="Shop"))], gold)
    assert r["field_accuracy"]["supplier"] == 1.0 and r["field_accuracy"]["total"] == 0.0
    assert any(f["cause"] == "wrong_total" for f in r["failures"])


def test_load_masks_reads_meta_files(tmp_path):
    (tmp_path / "cord_test_0001.json").write_text(json.dumps({"fields_present": ["total", "line_items"]}))
    assert load_masks(tmp_path) == {"cord_test_0001": {"total", "line_items"}}
