"""A failing model must send the invoice to the review queue with a reason, never crash
ingestion and never put a guess in the ledger."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from app import extractor, ledger, service
from app.llm_local import OllamaError

GOOD = {"supplier": {"name": "Shop"}, "customer": {"name": "Ali"}, "invoice_no": "INV-1",
        "issue_date": "2026-01-05", "due_date": "2026-02-05",
        "line_items": [{"description": "Rice", "qty": "2", "unit_price": "50", "amount": "100"}],
        "subtotal": "100", "tax": "0", "total": "100", "currency": "PKR"}


class FakeClient:
    """Plays back a list of replies; an Exception in the list is raised instead."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(content=[SimpleNamespace(text=r)],
                               usage=SimpleNamespace(input_tokens=5, output_tokens=5))


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "inv.png"
    Image.new("RGB", (20, 20), "white").save(p)
    return str(p)


def _run(monkeypatch, img, replies, system="vlm"):
    fake = FakeClient(replies)
    monkeypatch.setattr(extractor, "_client", lambda: fake)
    con = ledger.connect()
    out = service.process_invoice(con, img, system=system)
    return out, con, fake


def _queue(con):
    return con.execute("SELECT reason, status FROM review_queue").fetchall()


def test_good_output_is_accepted(monkeypatch, img):
    out, con, _ = _run(monkeypatch, img, [json.dumps(GOOD)])
    assert out["status"] == "accepted" and not _queue(con)


def test_timeout_is_retried_once_then_queued_with_reason(monkeypatch, img):
    err = OllamaError("timed out after 120s", transient=True)
    out, con, fake = _run(monkeypatch, img, [err, err])
    assert fake.calls == 2 and out["status"] == "queued"
    assert "timed out" in _queue(con)[0][0] and con.execute("SELECT COUNT(*) FROM invoices").fetchone()[0] == 0


def test_transient_error_then_success_is_accepted(monkeypatch, img):
    out, con, fake = _run(monkeypatch, img, [OllamaError("busy", transient=True), json.dumps(GOOD)])
    assert out["status"] == "accepted" and fake.calls == 2


def test_permanent_error_is_not_retried(monkeypatch, img):
    out, con, fake = _run(monkeypatch, img, [OllamaError("model not found", transient=False)])
    assert fake.calls == 1 and out["status"] == "queued" and "model not found" in _queue(con)[0][0]


@pytest.mark.parametrize("bad", ["", "I cannot read this image", "{not json}", '{"total": "abc"}', "[1,2,3]"])
def test_bad_model_output_is_queued_not_accepted(monkeypatch, img, bad):
    out, con, _ = _run(monkeypatch, img, [bad, bad])
    assert out["status"] == "queued" and _queue(con)[0][1] == "pending"
    assert con.execute("SELECT COUNT(*) FROM invoices").fetchone()[0] == 0


def test_bad_json_then_valid_json_on_retry_is_accepted(monkeypatch, img):
    out, _, fake = _run(monkeypatch, img, ["{oops", json.dumps(GOOD)])
    assert out["status"] == "accepted" and fake.calls == 2


def test_missing_image_file_is_queued(monkeypatch, tmp_path):
    out, con, _ = _run(monkeypatch, str(tmp_path / "nope.png"), [])
    assert out["status"] == "queued" and "image" in _queue(con)[0][0]


def test_extractor_that_raises_is_queued_not_a_crash():
    con = ledger.connect()
    def boom(path):
        raise RuntimeError("segfault in ocr")
    out = service.process_invoice(con, "x.png", extractor=boom)
    assert out["status"] == "queued" and "extractor_crashed" in _queue(con)[0][0]
    assert con.execute("SELECT outcome FROM extraction_runs").fetchone()[0] == "queued_extraction_failed"


def test_ocr_llm_path_also_retries_transient(monkeypatch, img):
    monkeypatch.setattr(extractor, "ocr_text", lambda p: "Invoice INV-1 total 100")
    err = OllamaError("timed out", transient=True)
    out, _, fake = _run(monkeypatch, img, [err, json.dumps(GOOD)], system="ocr_llm")
    assert out["status"] == "accepted" and fake.calls == 2
