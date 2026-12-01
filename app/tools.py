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


# Raised when the model cannot be reached even after a retry. The API turns it into a
# 503 with this message, so the owner sees what is wrong instead of a server error.
class ChatUnavailable(RuntimeError):
    pass


# Anthropic SDK errors that are worth one more try, matched by name so the SDK is not
# imported when the app runs on Ollama.
_TRANSIENT_API_ERRORS = {"APIConnectionError", "APITimeoutError", "RateLimitError",
                         "InternalServerError", "OverloadedError"}


def _is_transient(e: Exception) -> bool:
    if getattr(e, "transient", False):
        return True
    return type(e).__name__ in _TRANSIENT_API_ERRORS


# One retry after a short pause for transient failures; anything else, or a second
# failure, becomes ChatUnavailable with a message a person can act on.
def _create_with_retry(client, **kwargs):
    import os
    import time
    attempts = 2
    for attempt in range(attempts):
        try:
            return client.messages.create(**kwargs)
        except Exception as e:
            if _is_transient(e) and attempt < attempts - 1:
                time.sleep(float(os.getenv("KHATA_CHAT_RETRY_DELAY", "1.0")))
                continue
            raise ChatUnavailable(f"The language model is unavailable right now ({e}). "
                                  "Ledger data is unaffected; please try again.") from e


# A tool that fails on bad arguments (missing customer, non-numeric invoice id, ...)
# returns an error the model can read and correct, instead of ending the turn.
def safe_dispatch(con: sqlite3.Connection, name: str, args: dict, today: date | None = None) -> tuple[dict, str | None]:
    try:
        return dispatch(con, name, args, today), None
    except (KeyError, ValueError, TypeError, ArithmeticError) as e:
        err = f"{type(e).__name__}: {e}"
        return {"error": "invalid_arguments", "tool": name, "detail": err[:200]}, err


# Bump CHAT_PROMPT_VERSION whenever CHAT_SYSTEM or the tool descriptions change, so
# logged calls and benchmark results can be tied to the prompt that produced them.
CHAT_PROMPT_VERSION = "chat-v1"
EMPTY_ANSWER = "Sorry, I could not produce an answer. Please rephrase the question."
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
        r = _create_with_retry(client, model=model, max_tokens=800, system=system,
                               tools=TOOL_SPECS, messages=msgs)
        if r.stop_reason != "tool_use":
            answer = "".join(b.text for b in r.content if b.type == "text").strip()
            return answer or EMPTY_ANSWER
        msgs.append({"role": "assistant", "content": r.content})
        results = []
        for b in r.content:
            if b.type == "tool_use":
                t0 = time.perf_counter()
                out, err = safe_dispatch(con, b.name, dict(b.input or {}), today)
                observability.log_tool_call(b.name, dict(b.input or {}), time.perf_counter() - t0, err)
                if trace is not None:
                    trace.append({"name": b.name, "args": dict(b.input), "result": out})
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out)})
        msgs.append({"role": "user", "content": results})
    return "Sorry, I could not complete that request."
