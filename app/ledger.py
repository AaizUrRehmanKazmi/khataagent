"""Ledger: SQLite by default (zero-setup, reproducible), any SQLAlchemy URL later.

All balances, ageing and overdue lists come from SQL/Python here. The LLM never
computes a number; chat tools call these functions.
"""
from __future__ import annotations

import difflib
import re
import sqlite3
from datetime import date
from decimal import Decimal
from typing import Optional

from .schemas import ExtractedInvoice

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers(
  id INTEGER PRIMARY KEY, canonical_name TEXT UNIQUE NOT NULL,
  aliases TEXT DEFAULT '', email TEXT, telegram_id TEXT);
CREATE TABLE IF NOT EXISTS invoices(
  id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
  invoice_no TEXT NOT NULL, issue_date TEXT NOT NULL, due_date TEXT,
  subtotal TEXT NOT NULL, tax TEXT NOT NULL, total TEXT NOT NULL,
  currency TEXT NOT NULL, source_file TEXT, search_text TEXT DEFAULT '',
  UNIQUE(customer_id, invoice_no));
CREATE TABLE IF NOT EXISTS line_items(
  id INTEGER PRIMARY KEY, invoice_id INTEGER NOT NULL REFERENCES invoices(id),
  description TEXT, qty TEXT, unit_price TEXT, amount TEXT);
CREATE TABLE IF NOT EXISTS payments(
  id INTEGER PRIMARY KEY, invoice_id INTEGER NOT NULL REFERENCES invoices(id),
  amount TEXT NOT NULL, paid_on TEXT NOT NULL, method TEXT);
CREATE TABLE IF NOT EXISTS reminders(
  id INTEGER PRIMARY KEY, invoice_id INTEGER NOT NULL REFERENCES invoices(id),
  level INTEGER, channel TEXT, sent_on TEXT, status TEXT, message TEXT,
  to_addr TEXT, subject TEXT);
CREATE TABLE IF NOT EXISTS review_queue(
  id INTEGER PRIMARY KEY, source_file TEXT, system TEXT, status TEXT NOT NULL DEFAULT 'pending',
  reason TEXT, extracted_json TEXT, created_on TEXT, resolved_invoice_id INTEGER);
CREATE TABLE IF NOT EXISTS extraction_runs(
  id INTEGER PRIMARY KEY, source_file TEXT, system TEXT, prompt_version TEXT, model TEXT,
  latency_s REAL, input_tokens INTEGER, output_tokens INTEGER, retries INTEGER,
  outcome TEXT, error TEXT, created_on TEXT);
"""

BUCKETS = [("current", None, 0), ("1-30", 1, 30), ("31-60", 31, 60),
           ("61-90", 61, 90), ("90+", 91, None)]


def connect(path: str = ":memory:") -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _norm(name: str) -> str:
    n = name.lower()
    n = re.sub(r"\b(m/s|messrs|pvt|private|ltd|limited|co|company|traders?|and|&)\b", " ", n)
    return re.sub(r"[^a-z0-9]+", " ", n).strip()


def resolve_customer(con: sqlite3.Connection, name: str, create: bool = True,
                     threshold: float = 0.82) -> Optional[int]:
    """Entity resolution: exact/alias match, then fuzzy; else create (or None)."""
    rows = con.execute("SELECT id, canonical_name, aliases FROM customers").fetchall()
    target = _norm(name)
    best_id, best = None, 0.0
    for r in rows:
        names = [r["canonical_name"]] + [a for a in r["aliases"].split("|") if a]
        for n in names:
            score = difflib.SequenceMatcher(None, target, _norm(n)).ratio()
            if score > best:
                best_id, best = r["id"], score
    if best_id is not None and best >= threshold:
        row = con.execute("SELECT aliases FROM customers WHERE id=?", (best_id,)).fetchone()
        aliases = [a for a in row["aliases"].split("|") if a]
        if name not in aliases:
            aliases.append(name)
            con.execute("UPDATE customers SET aliases=? WHERE id=?", ("|".join(aliases), best_id))
        return best_id
    if not create:
        return None
    cur = con.execute("INSERT INTO customers(canonical_name) VALUES(?)", (name,))
    return cur.lastrowid


class DuplicateInvoice(Exception):
    pass


def add_invoice(con: sqlite3.Connection, inv: ExtractedInvoice,
                source_file: str | None = None) -> int:
    cid = resolve_customer(con, inv.customer.name)
    text = " ".join([inv.supplier.name, inv.customer.name] + [li.description for li in inv.line_items])
    try:
        cur = con.execute(
            "INSERT INTO invoices(customer_id,invoice_no,issue_date,due_date,subtotal,tax,total,"
            "currency,source_file,search_text) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (cid, inv.invoice_no, inv.issue_date.isoformat(),
             inv.due_date.isoformat() if inv.due_date else None,
             str(inv.subtotal), str(inv.tax), str(inv.total), inv.currency, source_file, text))
    except sqlite3.IntegrityError as e:
        raise DuplicateInvoice(f"{inv.customer.name}/{inv.invoice_no}") from e
    iid = cur.lastrowid
    for li in inv.line_items:
        con.execute("INSERT INTO line_items(invoice_id,description,qty,unit_price,amount) VALUES(?,?,?,?,?)",
                    (iid, li.description, str(li.qty), str(li.unit_price), str(li.amount)))
    con.commit()
    return iid


def record_payment(con: sqlite3.Connection, invoice_id: int, amount: Decimal,
                   paid_on: date, method: str = "cash") -> None:
    if amount <= 0:
        raise ValueError("payment must be positive")
    con.execute("INSERT INTO payments(invoice_id,amount,paid_on,method) VALUES(?,?,?,?)",
                (invoice_id, str(amount), paid_on.isoformat(), method))
    con.commit()


def invoice_outstanding(con: sqlite3.Connection, invoice_id: int) -> Decimal:
    total = Decimal(con.execute("SELECT total FROM invoices WHERE id=?", (invoice_id,)).fetchone()[0])
    paid = sum((Decimal(r[0]) for r in con.execute(
        "SELECT amount FROM payments WHERE invoice_id=?", (invoice_id,))), Decimal("0"))
    return total - paid


def _open_invoices(con: sqlite3.Connection, customer_id: int | None = None):
    q = "SELECT i.*, c.canonical_name FROM invoices i JOIN customers c ON c.id=i.customer_id"
    args: tuple = ()
    if customer_id is not None:
        q += " WHERE i.customer_id=?"
        args = (customer_id,)
    out = []
    for r in con.execute(q, args):
        bal = invoice_outstanding(con, r["id"])
        if bal > 0:
            out.append((r, bal))
    return out


def days_overdue(row, today: date) -> int:
    due = row["due_date"] or row["issue_date"]
    return (today - date.fromisoformat(due)).days


def bucket_of(days: int) -> str:
    if days <= 0:
        return "current"
    for label, lo, hi in BUCKETS[1:]:
        if (lo is None or days >= lo) and (hi is None or days <= hi):
            return label
    return "90+"


def customer_balance(con: sqlite3.Connection, customer_id: int, today: date) -> dict:
    ageing = {b[0]: Decimal("0") for b in BUCKETS}
    total = Decimal("0")
    for row, bal in _open_invoices(con, customer_id):
        ageing[bucket_of(days_overdue(row, today))] += bal
        total += bal
    return {"customer_id": customer_id, "outstanding": total, "ageing": ageing}


def overdue_invoices(con: sqlite3.Connection, today: date, min_days: int = 1) -> list[dict]:
    out = []
    for row, bal in _open_invoices(con):
        d = days_overdue(row, today)
        if d >= min_days:
            out.append({"invoice_id": row["id"], "customer": row["canonical_name"],
                        "invoice_no": row["invoice_no"], "outstanding": bal, "days_overdue": d})
    return sorted(out, key=lambda x: -x["days_overdue"])


def search_invoices_keyword(con: sqlite3.Connection, query: str, limit: int = 5) -> list[dict]:
    """Keyword baseline for retrieval. The pgvector/embedding retriever is compared against this."""
    terms = [t for t in re.split(r"\W+", query.lower()) if len(t) > 2]
    scored = []
    for r in con.execute("SELECT id, invoice_no, search_text, issue_date FROM invoices"):
        text = r["search_text"].lower()
        s = sum(t in text for t in terms)
        if s:
            scored.append((s, {"invoice_id": r["id"], "invoice_no": r["invoice_no"],
                               "issue_date": r["issue_date"]}))
    scored.sort(key=lambda x: -x[0])
    return [d for _, d in scored[:limit]]
