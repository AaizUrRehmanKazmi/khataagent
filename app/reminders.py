"""Reminder agent: rules decide WHO/WHEN/WHICH LEVEL (code), an LLM may draft the
wording, and a code guardrail verifies the draft before anything is sent.

Safety properties (explain these in the viva):
  * The LLM sees only structured facts, never free-form customer text beyond a
    sanitised, length-limited name.
  * Amount and invoice number in the message are checked against the ledger by
    code; a draft that does not contain them (or contains links) is replaced by
    a fixed template.
  * Three modes: "dry_run" (nothing sent, nothing stored), "approval" (stored as
    pending_approval, a human releases it), "send" (sent immediately).
  * Idempotent: an invoice is not reminded again within MIN_GAP_DAYS.
"""
from __future__ import annotations

import os
import re
import smtplib
import sqlite3
from datetime import date, timedelta
from decimal import Decimal
from email.message import EmailMessage
from typing import Callable, Optional, Protocol

from . import ledger
from .llm_local import get_client, resolve_model

MIN_GAP_DAYS = 7
MODES = ("dry_run", "approval", "send")


def level_for(days_overdue: int) -> int:
    """1 friendly (1-7 days), 2 firm (8-21), 3 final notice (22+)."""
    if days_overdue <= 7:
        return 1
    if days_overdue <= 21:
        return 2
    return 3


def _clean(s: str, limit: int = 60) -> str:
    return re.sub(r"[\r\n\t<>]+", " ", s).strip()[:limit]


def fmt_amount(currency: str, amount: Decimal) -> str:
    return f"{currency} {amount:,.2f}"


def template_body(f: dict) -> str:
    amt = fmt_amount(f["currency"], f["outstanding"])
    base = (f"Invoice {f['invoice_no']} for {amt} was due on {f['due_date']} "
            f"and is now {f['days_overdue']} days overdue.")
    if f["level"] == 1:
        return (f"Dear {f['customer']},\n\nA friendly reminder: {base} "
                "If you have already paid, please ignore this message.\n\nThank you.")
    if f["level"] == 2:
        return (f"Dear {f['customer']},\n\n{base} Please arrange payment as soon as possible "
                "or reply to let us know when we can expect it.\n\nRegards.")
    return (f"Dear {f['customer']},\n\nFINAL NOTICE: {base} Please settle this balance immediately "
            "or contact us today to agree a payment plan.\n\nRegards.")


def guardrail_ok(body: str, f: dict) -> bool:
    """Code check on any model-written draft."""
    if fmt_amount(f["currency"], f["outstanding"]) not in body:
        return False
    if f["invoice_no"] not in body:
        return False
    if re.search(r"https?://|www\.", body, re.I):
        return False
    return len(body) <= 1200


Drafter = Callable[[dict], str]


def llm_drafter(f: dict) -> str:
    """Optional: ask an LLM for the wording. Facts only; it must not do arithmetic."""
    tone = {1: "friendly", 2: "firm but polite", 3: "firm final notice, still professional"}[f["level"]]
    prompt = (f"Write a short, {tone} payment reminder email body (no subject line, no links). "
              f"Include exactly these facts verbatim: customer '{f['customer']}', invoice number "
              f"'{f['invoice_no']}', outstanding amount '{fmt_amount(f['currency'], f['outstanding'])}', "
              f"due date {f['due_date']}, {f['days_overdue']} days overdue. Do not invent any other figures.")
    client = get_client(component="reminder", prompt_version="reminder-v1")
    r = client.messages.create(
        model=resolve_model(os.getenv("KHATA_MODEL"), "claude-sonnet-5-5"), max_tokens=400,
        messages=[{"role": "user", "content": prompt}])
    return r.content[0].text


def build_message(f: dict, drafter: Drafter | None) -> tuple[str, str]:
    """Returns (body, source) where source is 'llm' or 'template'."""
    if drafter is not None:
        try:
            body = drafter(f)
            if guardrail_ok(body, f):
                return body, "llm"
        except Exception:
            pass
    return template_body(f), "template"


class Sender(Protocol):
    def send(self, to: str, subject: str, body: str) -> None: ...


class SMTPSender:
    """Gmail via SMTP with an app password (GMAIL_USER, GMAIL_APP_PASSWORD env vars).
    EmailMessage rejects newlines in headers, which blocks header injection."""

    def __init__(self, user: str | None = None, password: str | None = None,
                 host: str = "smtp.gmail.com", port: int = 465):
        self.user = user or os.environ["GMAIL_USER"]
        self.password = password or os.environ["GMAIL_APP_PASSWORD"]
        self.host, self.port = host, port

    def send(self, to: str, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = self.user, to, subject
        msg.set_content(body)
        with smtplib.SMTP_SSL(self.host, self.port, timeout=20) as s:
            s.login(self.user, self.password)
            s.send_message(msg)


def _candidates(con: sqlite3.Connection, today: date) -> list[dict]:
    out = []
    for o in ledger.overdue_invoices(con, today, 1):
        row = con.execute(
            "SELECT i.due_date, i.issue_date, i.currency, c.email, c.canonical_name "
            "FROM invoices i JOIN customers c ON c.id=i.customer_id WHERE i.id=?",
            (o["invoice_id"],)).fetchone()
        out.append({
            "invoice_id": o["invoice_id"], "customer": _clean(row["canonical_name"]),
            "invoice_no": _clean(o["invoice_no"], 40), "outstanding": o["outstanding"],
            "days_overdue": o["days_overdue"], "due_date": row["due_date"] or row["issue_date"],
            "currency": row["currency"], "email": row["email"],
            "level": level_for(o["days_overdue"])})
    return out


def _recently_reminded(con: sqlite3.Connection, invoice_id: int, today: date) -> bool:
    since = (today - timedelta(days=MIN_GAP_DAYS)).isoformat()
    return con.execute(
        "SELECT 1 FROM reminders WHERE invoice_id=? AND status IN ('sent','pending_approval') "
        "AND sent_on>=?", (invoice_id, since)).fetchone() is not None


def run_reminders(con: sqlite3.Connection, today: date, sender: Sender | None = None,
                  drafter: Drafter | None = None, mode: str = "dry_run") -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "send" and sender is None:
        raise ValueError("send mode needs a sender")
    results = []
    for f in _candidates(con, today):
        base = {"invoice_id": f["invoice_id"], "customer": f["customer"],
                "invoice_no": f["invoice_no"], "level": f["level"],
                "outstanding": str(f["outstanding"])}
        if _recently_reminded(con, f["invoice_id"], today):
            results.append({**base, "status": "skipped_recent"})
            continue
        if not f["email"]:
            results.append({**base, "status": "skipped_no_email"})
            continue
        body, source = build_message(f, drafter)
        subject = f"Payment reminder: invoice {f['invoice_no']}"
        res = {**base, "to": f["email"], "subject": subject, "body": body, "draft_source": source}
        if mode == "dry_run":
            results.append({**res, "status": "dry_run"})
            continue
        status = "pending_approval"
        if mode == "send":
            try:
                sender.send(f["email"], subject, body)
                status = "sent"
            except Exception as e:
                status = "failed"
                res["error"] = str(e)[:200]
        con.execute(
            "INSERT INTO reminders(invoice_id,level,channel,sent_on,status,message,to_addr,subject) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (f["invoice_id"], f["level"], "email", today.isoformat(), status, body, f["email"], subject))
        con.commit()
        results.append({**res, "status": status})
    return results


def approve_reminder(con: sqlite3.Connection, reminder_id: int, sender: Sender,
                     today: date | None = None) -> dict:
    today = today or date.today()
    r = con.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
    if r is None:
        raise KeyError(reminder_id)
    if r["status"] != "pending_approval":
        raise ValueError(f"reminder is {r['status']}")
    if ledger.invoice_outstanding(con, r["invoice_id"]) <= 0:      # paid since it was drafted
        con.execute("UPDATE reminders SET status='cancelled' WHERE id=?", (reminder_id,))
        con.commit()
        return {"status": "cancelled", "reason": "invoice_paid"}
    try:
        sender.send(r["to_addr"], r["subject"], r["message"])
    except Exception as e:
        con.execute("UPDATE reminders SET status='failed' WHERE id=?", (reminder_id,))
        con.commit()
        return {"status": "failed", "error": str(e)[:200]}
    con.execute("UPDATE reminders SET status='sent', sent_on=? WHERE id=?",
                (today.isoformat(), reminder_id))
    con.commit()
    return {"status": "sent"}


def reject_reminder(con: sqlite3.Connection, reminder_id: int) -> None:
    con.execute("UPDATE reminders SET status='rejected' WHERE id=? AND status='pending_approval'",
                (reminder_id,))
    con.commit()
