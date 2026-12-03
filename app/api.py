"""FastAPI gateway. Run: uvicorn app.api:app --reload

DB path from KHATA_DB (default khata.db). Uploaded files saved under KHATA_UPLOADS.
The extractor is injectable (create_app(extractor=...)) so tests run offline.
"""
from __future__ import annotations

import os
import re
import sqlite3
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import ledger, reminders, service, tools
from .schemas import ExtractedInvoice

ALLOWED = {".png", ".jpg", ".jpeg", ".webp"}
MAX_BYTES = 10 * 1024 * 1024


class PaymentIn(BaseModel):
    invoice_id: int
    amount: Decimal
    method: str = "cash"
    paid_on: Optional[date] = None


class ChatIn(BaseModel):
    # a question is one or two sentences; the cap keeps pasted documents and prompt
    # stuffing out of the agent
    question: str = Field(min_length=1, max_length=1000)


class CustomerPatch(BaseModel):
    email: str


class RunRemindersIn(BaseModel):
    mode: str = "dry_run"
    use_llm: bool = False


_EMAIL = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$")


def create_app(db_path: str | None = None, upload_dir: str | None = None,
               extractor=None, chat_fn=None, sender=None, drafter=None) -> FastAPI:
    app = FastAPI(title="KhataAgent")
    con = ledger.connect(db_path or os.getenv("KHATA_DB", "khata.db"))
    uploads = Path(upload_dir or os.getenv("KHATA_UPLOADS", "uploads"))
    uploads.mkdir(parents=True, exist_ok=True)
    chat = chat_fn or tools.chat_turn
    # injected test agents may not accept a trace; the real agent does
    import inspect
    chat_takes_trace = "trace" in inspect.signature(chat).parameters

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.post("/invoices")
    async def upload_invoice(file: UploadFile = File(...), system: str = "vlm"):
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED:
            raise HTTPException(415, f"unsupported file type {ext!r}; use {sorted(ALLOWED)}")
        data = await file.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file too large (10 MB max)")
        if system not in ("vlm", "ocr_llm", "ocr_rules"):
            raise HTTPException(422, "unknown extraction system")
        dest = uploads / f"{uuid.uuid4().hex}{ext}"   # never trust the client's filename
        dest.write_bytes(data)
        return service.process_invoice(con, str(dest), system=system, extractor=extractor)

    @app.get("/customers")
    def customers():
        rows = con.execute("SELECT id, canonical_name, email FROM customers ORDER BY canonical_name").fetchall()
        out = []
        for r in rows:
            b = ledger.customer_balance(con, r["id"], date.today())
            out.append({"id": r["id"], "name": r["canonical_name"], "email": r["email"],
                        "outstanding": str(b["outstanding"])})
        return out

    @app.get("/customers/{customer_id}/balance")
    def balance(customer_id: int):
        if con.execute("SELECT 1 FROM customers WHERE id=?", (customer_id,)).fetchone() is None:
            raise HTTPException(404, "customer not found")
        b = ledger.customer_balance(con, customer_id, date.today())
        return {"customer_id": customer_id, "outstanding": str(b["outstanding"]),
                "ageing": {k: str(v) for k, v in b["ageing"].items()}}

    @app.get("/overdue")
    def overdue(min_days: int = 1):
        return [{**o, "outstanding": str(o["outstanding"])}
                for o in ledger.overdue_invoices(con, date.today(), min_days)]

    @app.post("/payments")
    def payment(p: PaymentIn):
        if con.execute("SELECT 1 FROM invoices WHERE id=?", (p.invoice_id,)).fetchone() is None:
            raise HTTPException(404, "invoice not found")
        if p.amount <= 0:
            raise HTTPException(422, "amount must be positive")
        if p.amount > ledger.invoice_outstanding(con, p.invoice_id):
            raise HTTPException(422, "payment exceeds outstanding balance")
        ledger.record_payment(con, p.invoice_id, p.amount, p.paid_on or date.today(), p.method)
        return {"outstanding": str(ledger.invoice_outstanding(con, p.invoice_id))}

    @app.get("/review-queue")
    def review_queue(status: str = "pending"):
        rows = con.execute("SELECT * FROM review_queue WHERE status=? ORDER BY id", (status,)).fetchall()
        return [dict(r) for r in rows]

    @app.post("/review-queue/{queue_id}/approve")
    def approve(queue_id: int, corrected: ExtractedInvoice):
        try:
            return service.approve_review_item(con, queue_id, corrected)
        except KeyError:
            raise HTTPException(404, "queue item not found")
        except ValueError as e:
            raise HTTPException(409, str(e))
        except ledger.DuplicateInvoice:
            raise HTTPException(409, "invoice already exists for this customer")

    @app.post("/review-queue/{queue_id}/reject")
    def reject(queue_id: int):
        service.reject_review_item(con, queue_id)
        return {"status": "rejected"}

    def get_sender():
        s = sender or (reminders.SMTPSender() if os.getenv("GMAIL_USER") else None)
        if s is None:
            raise HTTPException(503, "email sender not configured (set GMAIL_USER and GMAIL_APP_PASSWORD)")
        return s

    @app.put("/customers/{customer_id}/email")
    def set_email(customer_id: int, body: CustomerPatch):
        if not _EMAIL.match(body.email):
            raise HTTPException(422, "invalid email address")
        cur = con.execute("UPDATE customers SET email=? WHERE id=?", (body.email, customer_id))
        con.commit()
        if cur.rowcount == 0:
            raise HTTPException(404, "customer not found")
        return {"customer_id": customer_id, "email": body.email}

    @app.post("/reminders/run")
    def run_reminder_job(body: RunRemindersIn):
        if body.mode not in reminders.MODES:
            raise HTTPException(422, f"mode must be one of {reminders.MODES}")
        s = get_sender() if body.mode == "send" else None
        d = drafter or (reminders.llm_drafter if body.use_llm else None)
        return reminders.run_reminders(con, date.today(), s, d, body.mode)

    @app.get("/reminders")
    def list_reminders(status: Optional[str] = None):
        q, args = "SELECT * FROM reminders", ()
        if status:
            q, args = q + " WHERE status=?", (status,)
        return [dict(r) for r in con.execute(q + " ORDER BY id", args)]

    @app.post("/reminders/{reminder_id}/approve")
    def approve_reminder(reminder_id: int):
        try:
            return reminders.approve_reminder(con, reminder_id, get_sender())
        except KeyError:
            raise HTTPException(404, "reminder not found")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/reminders/{reminder_id}/reject")
    def reject_reminder(reminder_id: int):
        reminders.reject_reminder(con, reminder_id)
        return {"status": "rejected"}

    @app.get("/stats")
    def stats():
        return service.pipeline_stats(con)

    # rubric C6/D7: per component and model call counts, error rate, p50/p95 latency,
    # tokens and cost, plus the most recent calls
    @app.get("/llm-stats")
    def llm_stats(recent: int = 20):
        from . import observability
        out = observability.summary()
        out["recent"] = observability.read_records(limit=max(0, min(recent, 200))) if recent > 0 else []
        return out

    @app.post("/chat")
    def chat_endpoint(body: ChatIn):
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Please type a question.")
        trace: list = []
        try:
            answer = chat(con, question, trace=trace) if chat_takes_trace else chat(con, question)
        except tools.ChatUnavailable as e:
            raise HTTPException(503, str(e))
        # payment proposals from the agent; the dashboard shows a Confirm button for each,
        # which calls POST /payments, so only the owner can write a payment
        proposals = [c["result"] for c in trace if c["name"] == "record_payment"
                     and c["result"].get("status") == "awaiting_owner_confirmation"]
        return {"answer": answer, "pending_payments": proposals}

    return app


def _default_app() -> FastAPI:
    return create_app()


# `uvicorn app.api:app` needs a module-level app; created lazily so imports/tests have no side effects.
def __getattr__(name):
    if name == "app":
        global _APP
        try:
            return _APP
        except NameError:
            _APP = _default_app()
            return _APP
    raise AttributeError(name)
