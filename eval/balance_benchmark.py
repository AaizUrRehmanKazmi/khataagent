"""Generate a 60-query balance/overdue benchmark with gold answers computed by the
ledger on a seeded synthetic dataset, then score any answerer against it.

The deterministic tools answer 100% by construction; the interesting comparison
(rubric D3) is an LLM-only answerer (no tools) vs the tool-calling agent.
Usage:
  python -m eval.balance_benchmark --build results/balance_queries.json
  python -m eval.balance_benchmark --score results/balance_queries.json --mode tools|llm_only
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from app import ledger, tools
from app.schemas import ExtractedInvoice, LineItem, Party

TODAY = date(2026, 12, 1)
CUSTOMERS = ["Ali Traders", "Bismillah Store", "Khan Enterprises", "Noor Hardware", "Zeeshan Foods",
             "City Mart", "Pak Steel", "Green Valley Farms", "Lahore Tiles", "Metro Electric"]
ITEMS = [("Cement bag", 1450), ("Steel rod", 9200), ("Floor tile box", 3100), ("Paint bucket", 5400),
         ("LED bulb", 380), ("Rice sack", 7800), ("Cooking oil carton", 6200), ("Copper wire roll", 4300)]


def build_ledger(seed: int = 7):
    rng = random.Random(seed)
    con = ledger.connect()
    for c in CUSTOMERS:
        for k in range(rng.randint(3, 7)):
            issue = TODAY - timedelta(days=rng.randint(5, 150))
            lines = []
            for _ in range(rng.randint(1, 3)):
                name, price = rng.choice(ITEMS)
                qty = rng.randint(1, 20)
                lines.append(LineItem(description=name, qty=Decimal(qty), unit_price=Decimal(price),
                                      amount=Decimal(qty * price)))
            sub = sum((l.amount for l in lines), Decimal("0"))
            tax = (sub * Decimal("0.18")).quantize(Decimal("0.01"))
            inv = ExtractedInvoice(supplier=Party(name="My Shop"), customer=Party(name=c),
                                   invoice_no=f"{c[:2].upper()}-{k + 1:03d}", issue_date=issue,
                                   due_date=issue + timedelta(days=30), line_items=lines,
                                   subtotal=sub, tax=tax, total=sub + tax)
            iid = ledger.add_invoice(con, inv)
            if rng.random() < 0.35:
                ledger.record_payment(con, iid, (sub + tax) / 2, issue + timedelta(days=10))
            elif rng.random() < 0.25:
                ledger.record_payment(con, iid, sub + tax, issue + timedelta(days=12))
    return con


def build_queries(con, n=60, seed=11):
    rng = random.Random(seed)
    qs = []
    for i in range(n):
        kind = rng.choice(["balance", "balance_ageing", "overdue_count", "overdue_min"])
        c = rng.choice(CUSTOMERS)
        if kind == "balance":
            cid = ledger.resolve_customer(con, c, create=False)
            gold = str(ledger.customer_balance(con, cid, TODAY)["outstanding"])
            qs.append({"type": kind, "q": f"How much does {c} owe me?", "tool": "get_balance",
                       "args": {"customer": c}, "gold": gold})
        elif kind == "balance_ageing":
            cid = ledger.resolve_customer(con, c, create=False)
            bucket = rng.choice(["1-30", "31-60", "61-90", "90+"])
            gold = str(ledger.customer_balance(con, cid, TODAY)["ageing"][bucket])
            qs.append({"type": kind, "q": f"How much of {c}'s balance is {bucket} days overdue?",
                       "tool": "get_balance", "args": {"customer": c}, "bucket": bucket, "gold": gold})
        elif kind == "overdue_count":
            d = rng.choice([1, 30, 60])
            gold = str(len(ledger.overdue_invoices(con, TODAY, d)))
            qs.append({"type": kind, "q": f"How many invoices are overdue by at least {d} days?",
                       "tool": "list_overdue", "args": {"min_days": d}, "gold": gold})
        else:
            d = rng.choice([1, 30, 60])
            gold = str(sum((x["outstanding"] for x in ledger.overdue_invoices(con, TODAY, d)), Decimal("0")))
            qs.append({"type": kind, "q": f"What is the total outstanding on invoices overdue {d}+ days?",
                       "tool": "list_overdue", "args": {"min_days": d}, "gold": gold})
    return qs


def answer_with_tools(con, q) -> str:
    """Deterministic tool path (what the agent's tool call executes)."""
    r = tools.dispatch(con, q["tool"], q["args"], TODAY)
    if q["type"] == "balance":
        return r["outstanding"]
    if q["type"] == "balance_ageing":
        return r["ageing"][q["bucket"]]
    if q["type"] == "overdue_count":
        return str(len(r["overdue"]))
    return str(sum((Decimal(x["outstanding"]) for x in r["overdue"]), Decimal("0")))


def _ledger_context(con) -> str:
    """Serialize all customers, invoices, and payments into plain text for the LLM-only baseline."""
    rows = con.execute(
        "SELECT i.id, c.canonical_name, i.invoice_no, i.issue_date, i.due_date, i.total, "
        "COALESCE((SELECT SUM(p.amount) FROM payments p WHERE p.invoice_id = i.id), 0) AS paid "
        "FROM invoices i JOIN customers c ON c.id = i.customer_id ORDER BY i.id"
    ).fetchall()
    lines = [f"Today is {TODAY.isoformat()}.", "Invoices (id | customer | no | issue | due | total | paid):"]
    for r in rows:
        lines.append(f"{r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]}")
    return "\n".join(lines)


def answer_llm_only(con, q, client=None, model: str = "claude-haiku-4-5-20251001") -> str | None:
    """LLM-only baseline (no tools): serializes the ledger into the prompt and asks for a single number."""
    import os
    import re
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    context = _ledger_context(con)
    prompt = (
        f"{context}\n\n"
        f"Question: {q['q']}\n"
        "Reply with ONLY the exact numeric answer (no currency symbol, no commas, no explanation)."
    )
    resp = client.messages.create(
        model=model,
        max_tokens=64,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip().replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    return m.group(0) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build")
    ap.add_argument("--score")
    ap.add_argument("--mode", default="tools", choices=["tools", "llm_only"])
    ap.add_argument("--model", default="claude-haiku-4-5-20251001")
    a = ap.parse_args()
    con = build_ledger()
    if a.build:
        qs = build_queries(con)
        Path(a.build).parent.mkdir(parents=True, exist_ok=True)
        Path(a.build).write_text(json.dumps(qs, indent=2))
        print(f"wrote {len(qs)} queries")
    if a.score:
        qs = json.loads(Path(a.score).read_text())
        if a.mode == "tools":
            ok = sum(Decimal(answer_with_tools(con, q)) == Decimal(q["gold"]) for q in qs)
            print(f"tools exact-match: {ok}/{len(qs)}")
        else:
            ok = 0
            for q in qs:
                pred = answer_llm_only(con, q, model=a.model)
                if pred is not None and Decimal(pred) == Decimal(q["gold"]):
                    ok += 1
            print(f"llm_only exact-match: {ok}/{len(qs)}")


if __name__ == "__main__":
    main()
