"""Do the deterministic checks stop invoices with a known injected error? (rubric D1/D6)

50 invoices, each a clean invoice with exactly one error injected, plus 20 clean controls and
10 "self-consistent" errors. Every invoice goes through the real ingestion path
(app.service.process_invoice) with a fake extractor that returns it, so the result says what
the product does: queued for a human, or written to the ledger.

  error type          injected change                                    expected rule
  line_amount         qty x unit price != line amount                    line_amount
  subtotal            lines do not add up to the subtotal                subtotal
  total               subtotal + tax != total                            total
  negative            negative tax                                       negative
  future_date         issue date after today                             issue_date_future
  due_before_issue    due date before issue date                         due_before_issue
  empty_invoice_no    blank invoice number                               invoice_no
  empty_customer      blank customer                                     customer
  duplicate           the same invoice submitted twice                   duplicate

Self-consistent errors (a wrong digit in a price, with every total recomputed to match) cannot
be seen by arithmetic. They are reported separately and are NOT part of the recall target:
they are what the grounding check, the review queue and the owner's approval are for.

Usage: python -m eval.injected_errors --out results/injected_errors.json
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from app import ledger
from app.extractor import RunInfo
from app.schemas import ExtractedInvoice, LineItem, Party
from app.service import process_invoice

TODAY = date(2026, 12, 5)
TYPES = ["line_amount", "subtotal", "total", "negative", "future_date",
         "due_before_issue", "empty_invoice_no", "empty_customer", "duplicate"]
EXPECTED = {"line_amount": "line_amount", "subtotal": "subtotal", "total": "total", "negative": "negative",
            "future_date": "issue_date_future", "due_before_issue": "due_before_issue",
            "empty_invoice_no": "invoice_no", "empty_customer": "customer", "duplicate": "duplicate"}
CUSTOMERS = ["Ali Traders", "Khan Hardware", "Bilal Paints", "Noor Electric", "Rehman Steel",
             "Saeed Cement", "Zahid Tiles", "Iqbal Pipes", "Farooq Wood", "Haider Glass"]
ITEMS = ["Cement bag", "Steel rod", "Paint 4L", "PVC pipe", "Tile box", "Wire roll", "Door hinge", "Nails 1kg"]


def _q(x) -> Decimal:
    return Decimal(x).quantize(Decimal("0.01"))


def make_clean(rng: random.Random, i: int) -> ExtractedInvoice:
    items = []
    for _ in range(rng.randint(1, 4)):
        qty, price = rng.randint(1, 5), Decimal(rng.randrange(50, 5001, 50))
        items.append(LineItem(description=rng.choice(ITEMS), qty=Decimal(qty), unit_price=_q(price), amount=_q(qty * price)))
    subtotal = sum((li.amount for li in items), Decimal("0"))
    tax = _q(subtotal * Decimal("0.17"))
    issue = date(2026, 1, 1) + timedelta(days=rng.randint(0, 300))
    return ExtractedInvoice(
        supplier=Party(name="Demo Supplier"), customer=Party(name=CUSTOMERS[i % len(CUSTOMERS)]),
        invoice_no=f"INV-{i:04d}", issue_date=issue, due_date=issue + timedelta(days=30),
        line_items=items, subtotal=_q(subtotal), tax=tax, total=_q(subtotal + tax), currency="PKR")


def inject(inv: ExtractedInvoice, kind: str) -> ExtractedInvoice:
    """Return a copy with exactly one error; other totals are kept consistent so only the
    intended rule can fire."""
    d = inv.model_copy(deep=True)
    if kind == "line_amount":
        d.line_items[0].amount += Decimal("100.00")
        d.subtotal = sum((li.amount for li in d.line_items), Decimal("0"))
        d.total = d.subtotal + d.tax
    elif kind == "subtotal":
        d.subtotal += Decimal("250.00")
        d.total = d.subtotal + d.tax
    elif kind == "total":
        d.total += Decimal("1000.00")
    elif kind == "negative":
        d.tax = -abs(d.tax) - Decimal("1.00")
        d.total = d.subtotal + d.tax
    elif kind == "future_date":
        d.issue_date = TODAY + timedelta(days=90)
        d.due_date = None
    elif kind == "due_before_issue":
        d.due_date = d.issue_date - timedelta(days=5)
    elif kind == "empty_invoice_no":
        d.invoice_no = "  "
    elif kind == "empty_customer":
        d.customer = Party(name="")
    elif kind == "duplicate":
        pass                                   # the error is submitting it twice
    return d


def make_self_consistent(inv: ExtractedInvoice) -> ExtractedInvoice:
    """A transposed digit in one unit price, with amount, subtotal and total recomputed."""
    d = inv.model_copy(deep=True)
    li = d.line_items[0]
    li.unit_price = _q(li.unit_price + Decimal("500"))
    li.amount = _q(li.unit_price * li.qty)
    d.subtotal = sum((x.amount for x in d.line_items), Decimal("0"))
    d.tax = _q(d.subtotal * Decimal("0.17"))
    d.total = d.subtotal + d.tax
    return d


def _submit(con, inv: ExtractedInvoice, tag: str) -> dict:
    return process_invoice(con, tag, extractor=lambda p: (inv, RunInfo("fake")), today=TODAY)


def run(n_injected: int = 50, n_clean: int = 20, n_consistent: int = 10, seed: int = 42) -> dict:
    rng = random.Random(seed)
    con = ledger.connect()
    n = 0

    def nxt():
        nonlocal n
        n += 1
        return make_clean(rng, n)

    by_type = {t: {"n": 0, "queued": 0, "expected_rule": 0} for t in TYPES}
    for k in range(n_injected):
        kind = TYPES[k % len(TYPES)]
        base = nxt()
        if kind == "duplicate":
            _submit(con, base, f"dup{k}a")           # first copy is accepted, the second is the error
            res = _submit(con, base, f"dup{k}b")
        else:
            res = _submit(con, inject(base, kind), f"inj{k}")
        row = by_type[kind]
        row["n"] += 1
        queued = res["status"] == "queued"
        row["queued"] += queued
        row["expected_rule"] += bool(queued and EXPECTED[kind] in str(res.get("reason")))

    clean_flagged = sum(_submit(con, nxt(), f"clean{k}")["status"] != "accepted" for k in range(n_clean))
    consistent_missed = sum(_submit(con, make_self_consistent(nxt()), f"sc{k}")["status"] == "accepted"
                            for k in range(n_consistent))
    q = sum(r["queued"] for r in by_type.values())
    e = sum(r["expected_rule"] for r in by_type.values())
    return {
        "injected": n_injected, "queued": q, "recall": q / n_injected,
        "caught_by_expected_rule": e, "rule_attribution_rate": e / n_injected,
        "by_type": by_type,
        "clean_controls": n_clean, "clean_wrongly_queued": clean_flagged,
        "false_alarm_rate": clean_flagged / n_clean if n_clean else None,
        "self_consistent_errors": n_consistent, "self_consistent_accepted": consistent_missed,
        "note": "self-consistent errors are outside the recall target: arithmetic cannot see them",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = run()
    text = json.dumps(rep, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
