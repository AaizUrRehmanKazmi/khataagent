"""Chat-agent tools (agentic tool calling). Every number comes from the ledger (SQL).

TOOL_SPECS is the Anthropic tool-calling schema; dispatch() executes a tool call
deterministically. The LLM only chooses a tool + arguments and phrases the result.
"""
from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal

from . import ledger, retrieval

TOOL_SPECS = [
    {"name": "get_balance",
     "description": "Exact outstanding balance and ageing buckets for one customer.",
     "input_schema": {"type": "object",
                      "properties": {"customer": {"type": "string"}}, "required": ["customer"]}},
    {"name": "list_overdue",
     "description": "Overdue invoices sorted by days overdue, with their count and total outstanding.",
     "input_schema": {"type": "object",
                      "properties": {"min_days": {"type": "integer", "default": 1}}}},
    {"name": "search_invoices",
     "description": "Fuzzy lookup of invoices by free text (items, supplier, customer).",
     "input_schema": {"type": "object",
                      "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "record_payment",
     "description": "Record a payment against an invoice. Requires user confirmation.",
     "input_schema": {"type": "object",
                      "properties": {"invoice_id": {"type": "integer"}, "amount": {"type": "string"},
                                     "confirmed": {"type": "boolean"}},
                      "required": ["invoice_id", "amount", "confirmed"]}},
]


def _jsonable(o):
    if isinstance(o, Decimal):
        return str(o)
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_jsonable(v) for v in o]
    return o


# Currency of the invoices behind a result, taken from the ledger so the model never has
# to guess it (a model left to guess wrote "$" for rupee balances).
def _currency(con: sqlite3.Connection, customer_id: int | None = None) -> str:
    sql, params = "SELECT DISTINCT currency FROM invoices", ()
    if customer_id is not None:
        sql, params = sql + " WHERE customer_id=?", (customer_id,)
    found = sorted({r[0] for r in con.execute(sql, params) if r[0]})
    return "/".join(found) or "PKR"


def dispatch(con: sqlite3.Connection, name: str, args: dict, today: date | None = None) -> dict:
    today = today or date.today()
    if name == "get_balance":
        cid = ledger.resolve_customer(con, args["customer"], create=False)
        if cid is None:
            return {"error": "customer_not_found", "customer": args["customer"]}
        return _jsonable({**ledger.customer_balance(con, cid, today), "currency": _currency(con, cid)})
    if name == "list_overdue":
        rows = ledger.overdue_invoices(con, today, int(args.get("min_days", 1)))
        # count and total are computed here so the model never has to add up the list itself
        return _jsonable({"overdue": rows, "count": len(rows),
                          "total_outstanding": sum((r["outstanding"] for r in rows), Decimal("0")),
                          "currency": _currency(con)})
    if name == "search_invoices":
        return {"results": retrieval.search(con, args["query"])}
    if name == "record_payment":
        if not args.get("confirmed"):
            return {"error": "confirmation_required"}
        ledger.record_payment(con, int(args["invoice_id"]), Decimal(args["amount"]), today)
        return {"ok": True,
                "outstanding": str(ledger.invoice_outstanding(con, int(args["invoice_id"])))}
    return {"error": f"unknown_tool:{name}"}


# Bump CHAT_PROMPT_VERSION whenever CHAT_SYSTEM or the tool descriptions change, so
# logged calls and benchmark results can be tied to the prompt that produced them.
CHAT_PROMPT_VERSION = "chat-v1"
CHAT_SYSTEM = ("You are KhataAgent. Never compute or estimate money yourself; always call a tool "
               "and quote its numbers exactly, with the currency the tool returns. "
               "Ask for confirmation before recording payments.")


def chat_turn(con: sqlite3.Connection, question: str, today: date | None = None,
              model: str | None = None, client=None, trace: list | None = None) -> str:
    """One agent loop. LLM picks tools; code executes; LLM phrases the exact result."""
    # client is an optional Anthropic-compatible client, so tests can pass a fake one.
    # trace, when given, collects every tool call as {"name", "args", "result"} so the
    # benchmark can score tool selection separately from the final answer.
    import json
    import time
    from . import observability
    observability.new_trace()
    if client is None:
        # Anthropic by default; KHATA_LLM_PROVIDER=ollama uses the local open-source model
        from .llm_local import get_client, resolve_model
        client = get_client(component="chat", prompt_version=CHAT_PROMPT_VERSION)
        model = resolve_model(model, "claude-sonnet-5-5")
    model = model or "claude-sonnet-5-5"
    msgs = [{"role": "user", "content": question}]
    system = CHAT_SYSTEM
    for _ in range(5):
        r = client.messages.create(model=model, max_tokens=800, system=system,
                                   tools=TOOL_SPECS, messages=msgs)
        if r.stop_reason != "tool_use":
            return "".join(b.text for b in r.content if b.type == "text")
        msgs.append({"role": "assistant", "content": r.content})
        results = []
        for b in r.content:
            if b.type == "tool_use":
                t0 = time.perf_counter()
                try:
                    out = dispatch(con, b.name, b.input, today)
                except Exception as e:
                    observability.log_tool_call(b.name, dict(b.input), time.perf_counter() - t0, f"{type(e).__name__}: {e}")
                    raise
                observability.log_tool_call(b.name, dict(b.input), time.perf_counter() - t0)
                if trace is not None:
                    trace.append({"name": b.name, "args": dict(b.input), "result": out})
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out)})
        msgs.append({"role": "user", "content": results})
    return "Sorry, I could not complete that request."
