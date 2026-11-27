import json
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.schemas import ExtractedInvoice, LineItem, Party
from eval import agreement
from eval.label_tool import create_label_app, index_images
from eval.metrics import load_gold
from eval.split import assign_split


def good_label(total="236.00", no="A-1", cust="Ali Traders"):
    return {"supplier": {"name": "Shop", "tax_id": None}, "customer": {"name": cust, "tax_id": None},
            "invoice_no": no, "issue_date": "2026-09-01", "due_date": "2026-10-01",
            "line_items": [{"description": "Cement bag", "qty": "2", "unit_price": "100", "amount": "200"}],
            "subtotal": "200", "tax": "36", "total": total, "currency": "PKR"}


@pytest.fixture
def env(tmp_path):
    imgs = tmp_path / "images"
    imgs.mkdir()
    for n in ("inv1", "inv2", "inv3"):
        (imgs / f"{n}.png").write_bytes(b"\x89PNG fake")
    return imgs, tmp_path / "data"


def client(env, **kw):
    imgs, data = env
    return TestClient(create_label_app(str(imgs), str(data), kw.pop("annotator", "aaiz"), **kw))


def test_split_is_deterministic_and_about_twenty_percent():
    assert all(assign_split(f"x{i}") == assign_split(f"x{i}") for i in range(50))
    dev = sum(assign_split(f"invoice_{i:04d}") == "dev" for i in range(2000))
    assert 0.16 < dev / 2000 < 0.24


def test_items_lists_images_with_status(env):
    c = client(env)
    d = c.get("/api/items").json()
    assert d["total"] == 3 and d["done"] == 0 and d["annotator"] == "aaiz"
    assert {i["stem"] for i in d["items"]} == {"inv1", "inv2", "inv3"}


def test_blank_template_for_unlabelled(env):
    d = client(env).get("/api/label/inv1").json()
    assert d["source"] == "blank" and d["label"]["invoice_no"] == ""


def test_save_writes_label_and_meta_in_split_dir_and_loads_for_eval(env):
    _, data = env
    c = client(env)
    r = c.post("/api/label/inv1", json={"label": good_label(), "notes": "blurry corner", "seconds": 41.26})
    assert r.status_code == 200
    split = assign_split("inv1")
    assert (data / split / "labels" / "inv1.json").exists()
    meta = json.loads((data / split / "meta" / "inv1.json").read_text())
    assert meta["annotator"] == "aaiz" and meta["seconds"] == 41.3 and meta["notes"] == "blurry corner"
    gold = load_gold(str(data / split / "labels"))                     # same loader the evaluation uses
    assert gold["inv1"].total == Decimal("236.00")
    assert c.get("/api/items").json()["done"] == 1
    assert c.get("/api/label/inv1").json()["source"] == "saved"


def test_inconsistent_numbers_rejected_unless_flagged_as_printed(env):
    c = client(env)
    r = c.post("/api/label/inv1", json={"label": good_label(total="999")})
    assert r.status_code == 422 and any(i["rule"] == "total" for i in r.json()["detail"]["issues"])
    assert c.get("/api/items").json()["done"] == 0
    ok = c.post("/api/label/inv1", json={"label": good_label(total="999"), "printed_inconsistent": True})
    assert ok.status_code == 200
    _, data = env
    meta = json.loads((data / assign_split("inv1") / "meta" / "inv1.json").read_text())
    assert meta["printed_inconsistent"] is True and meta["validation_issues_at_save"]


def test_malformed_label_is_rejected(env):
    bad = good_label()
    bad["issue_date"] = ""
    assert client(env).post("/api/label/inv1", json={"label": bad}).status_code == 422


def test_unknown_or_traversal_names_are_404(env):
    c = client(env)
    for path in ("/api/image/nope", "/api/image/..%2f..%2fetc%2fpasswd", "/api/label/..%2fsecret"):
        assert c.get(path).status_code == 404
    assert c.post("/api/label/nope", json={"label": good_label()}).status_code == 404


def test_duplicate_stem_with_different_extension_is_an_error(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "a.jpg").write_bytes(b"x")
    with pytest.raises(ValueError):
        index_images(tmp_path)


def test_prefill_is_recorded_and_changed_fields_tracked(env):
    _, data = env
    pre = ExtractedInvoice.model_validate(good_label(total="236.00"))
    pre.customer = Party(name="Ali Trader")                              # model got the customer slightly wrong
    c = client(env, prefill=lambda path: pre, prefill_name="fake")
    d = c.get("/api/label/inv2").json()
    assert d["source"] == "prefill:fake" and d["label"]["customer"]["name"] == "Ali Trader"
    c.post("/api/label/inv2", json={"label": good_label(cust="Ali Traders")})
    meta = json.loads((data / assign_split("inv2") / "meta" / "inv2.json").read_text())
    assert meta["prefilled_from"] == "fake" and meta["fields_changed_from_prefill"] == ["customer"]


def test_failed_prefill_falls_back_to_blank(env):
    c = client(env, prefill=lambda p: None, prefill_name="fake")
    assert c.get("/api/label/inv3").json()["source"] == "blank"


def test_annotator_name_is_sanitised(env):
    assert client(env, annotator="../evil name!").get("/api/items").json()["annotator"] == "evilname"


def test_label_page_has_no_html_injection_sinks():
    page = (__import__("pathlib").Path(__file__).parent.parent / "eval/static/label.html").read_text()
    assert "innerHTML" not in page and "document.write" not in page


def test_agreement_metrics(env, tmp_path):
    imgs, data_a = env
    data_b = tmp_path / "data_b"
    ca = TestClient(create_label_app(str(imgs), str(data_a), "a"))
    cb = TestClient(create_label_app(str(imgs), str(data_b), "b"))
    for stem in ("inv1", "inv2"):
        ca.post(f"/api/label/{stem}", json={"label": good_label()})
    cb.post("/api/label/inv1", json={"label": good_label()})                        # identical
    cb.post("/api/label/inv2", json={"label": good_label(no="A-2")})                 # one field differs
    r = agreement.compare(agreement.load_all(str(data_a)), agreement.load_all(str(data_b)))
    assert r["n"] == 2 and r["fully_identical_records"] == 0.5
    assert r["field_agreement"]["invoice_no"] == 0.5 and r["field_agreement"]["total"] == 1.0
    assert [d for d in r["disagreements"] if d["field"] == "invoice_no"][0]["invoice"] in ("inv1", "inv2")
    assert agreement.compare({}, {}) == {"n": 0}
