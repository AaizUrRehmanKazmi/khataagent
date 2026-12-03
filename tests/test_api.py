from datetime import date, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.extractor import RunInfo
from app.schemas import ExtractedInvoice, LineItem, Party

TODAY = date.today()


def inv(no="A-1", cust="Ali Traders", total_override=None, issue=None):
    issue = issue or TODAY - timedelta(days=60)
    sub = Decimal("200")
    tax = Decimal("36")
    return ExtractedInvoice(
        supplier=Party(name="Shop"), customer=Party(name=cust), invoice_no=no, issue_date=issue,
        due_date=issue + timedelta(days=30),
        line_items=[LineItem(description="Cement bag", qty=Decimal(2), unit_price=Decimal(100),
                             amount=sub)],
        subtotal=sub, tax=tax, total=total_override if total_override is not None else sub + tax)


class FakeExtractor:
    """Returns queued results in order; None simulates an extraction failure."""

    def __init__(self, results):
        self.results = list(results)

    def __call__(self, path):
        r = self.results.pop(0)
        return r, RunInfo("fake", latency_s=0.01, input_tokens=100, output_tokens=50,
                          error=None if r else "bad json")


@pytest.fixture
def make_client(tmp_path):
    def _make(results, chat_fn=None):
        app = create_app(db_path=str(tmp_path / "t.db"), upload_dir=str(tmp_path / "up"),
                         extractor=FakeExtractor(results), chat_fn=chat_fn)
        return TestClient(app)
    return _make


def upload(c, name="x.png"):
    return c.post("/invoices", files={"file": (name, b"\x89PNG fake", "image/png")})


def test_good_invoice_is_auto_accepted_and_balance_exact(make_client):
    c = make_client([inv()])
    r = upload(c).json()
    assert r["status"] == "accepted"
    cid = c.get("/customers").json()[0]["id"]
    b = c.get(f"/customers/{cid}/balance").json()
    assert Decimal(b["outstanding"]) == Decimal("236")
    assert Decimal(b["ageing"]["1-30"]) == Decimal("236")      # due 30d after issue 60d ago -> 30 overdue
    assert Decimal(b["ageing"]["31-60"]) == Decimal("0")
    assert c.get("/stats").json()["auto_accept_rate"] == 1.0


def test_bad_total_goes_to_review_queue_not_ledger(make_client):
    c = make_client([inv(total_override=Decimal("999"))])
    r = upload(c).json()
    assert r["status"] == "queued" and "total" in r["reason"]
    assert c.get("/customers").json() == []
    q = c.get("/review-queue").json()
    assert len(q) == 1 and q[0]["status"] == "pending"


def test_extraction_failure_is_queued(make_client):
    c = make_client([None])
    r = upload(c).json()
    assert r["status"] == "queued" and r["reason"] == "extraction_failed"


def test_human_correction_is_revalidated_then_committed(make_client):
    c = make_client([inv(total_override=Decimal("999"))])
    qid = upload(c).json()["queue_id"]
    bad = inv(total_override=Decimal("998")).model_dump(mode="json")
    assert c.post(f"/review-queue/{qid}/approve", json=bad).json()["status"] == "still_invalid"
    good = inv().model_dump(mode="json")
    assert c.post(f"/review-queue/{qid}/approve", json=good).json()["status"] == "accepted"
    assert c.post(f"/review-queue/{qid}/approve", json=good).status_code == 409   # already resolved
    assert len(c.get("/customers").json()) == 1


def test_duplicate_is_queued(make_client):
    c = make_client([inv(), inv()])
    assert upload(c).json()["status"] == "accepted"
    r = upload(c).json()
    assert r["status"] == "queued" and r["reason"] == "duplicate"


def test_payment_rules(make_client):
    c = make_client([inv()])
    iid = upload(c).json()["invoice_id"]
    assert c.post("/payments", json={"invoice_id": iid, "amount": "1000"}).status_code == 422
    assert c.post("/payments", json={"invoice_id": iid, "amount": "-5"}).status_code == 422
    assert c.post("/payments", json={"invoice_id": 999, "amount": "5"}).status_code == 404
    r = c.post("/payments", json={"invoice_id": iid, "amount": "36"}).json()
    assert Decimal(r["outstanding"]) == Decimal("200")


def test_upload_rejects_bad_type_and_unknown_system(make_client):
    c = make_client([])
    assert c.post("/invoices", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert c.post("/invoices?system=nope",
                  files={"file": ("x.png", b"x", "image/png")}).status_code == 422


def test_overdue_and_missing_customer(make_client):
    c = make_client([inv()])
    upload(c)
    o = c.get("/overdue?min_days=1").json()
    assert len(o) == 1 and o[0]["days_overdue"] == 30
    assert c.get("/customers/999/balance").status_code == 404


def test_chat_endpoint_uses_injected_agent(make_client):
    c = make_client([], chat_fn=lambda con, q: f"echo:{q}")
    assert c.post("/chat", json={"question": "hi"}).json() == {"answer": "echo:hi", "pending_payments": []}


def test_dashboard_is_served_and_never_uses_innerhtml(make_client):
    c = make_client([])
    r = c.get("/")
    assert r.status_code == 200 and "KhataAgent" in r.text
    # untrusted OCR/customer text must only be rendered with textContent
    assert "innerHTML" not in r.text and "document.write" not in r.text


def test_customers_list_includes_email_field(make_client):
    c = make_client([inv()])
    upload(c)
    cust = c.get("/customers").json()[0]
    assert cust["email"] is None and "outstanding" in cust
