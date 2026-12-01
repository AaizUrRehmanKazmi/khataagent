# AI observability (rubric C6): every model call and every agent tool call is written
# as one JSON line with the component, provider, model, prompt version and prompt hash,
# latency, tokens, cost, status and error. /llm-stats and the dashboard read the same
# file, and so does the D7 performance report.
#
#   KHATA_LLM_LOG=logs/llm_calls.jsonl   where to write ("" turns logging off)
#   KHATA_LOCAL_COST_PER_HOUR=0.0        hosting cost in USD per hour of the machine that
#                                        runs Ollama; local calls are charged by latency
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# USD per million tokens (input, output) for API models; a local model costs nothing
# per token, only the machine time priced by KHATA_LOCAL_COST_PER_HOUR.
API_PRICES = {
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-haiku-5-5": (1.00, 5.00),
    "claude-opus-5-5": (5.00, 25.00),
}

_lock = threading.Lock()
# one id per user request (a chat turn, an invoice), so its model and tool calls group together
_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("khata_trace_id", default=None)


def log_path() -> Path | None:
    p = os.getenv("KHATA_LLM_LOG", "logs/llm_calls.jsonl")
    return Path(p) if p else None


def new_trace() -> str:
    tid = uuid.uuid4().hex[:12]
    _trace_id.set(tid)
    return tid


def prompt_hash(system: str | None) -> str:
    return hashlib.sha256((system or "").encode()).hexdigest()[:10]


def cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int, latency_s: float) -> float:
    if provider == "ollama":
        return float(os.getenv("KHATA_LOCAL_COST_PER_HOUR", "0") or 0) * latency_s / 3600
    pin, pout = API_PRICES.get(model, (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


def write(record: dict) -> None:
    path = log_path()
    if path is None:
        return
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
              "trace_id": _trace_id.get(), **record}
    # logging must never break the product, so disk errors are swallowed
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass


def log_tool_call(name: str, args: dict, latency_s: float, error: str | None = None) -> None:
    write({"kind": "tool", "component": "chat", "tool": name, "args": args,
           "latency_s": round(latency_s, 4), "status": "error" if error else "ok", "error": error})


# Wraps any Anthropic-compatible client (the real SDK or OllamaClient) so that every
# messages.create call is logged without the callers changing how they call it.
class LoggedClient:
    def __init__(self, inner, provider: str, component: str, prompt_version: str):
        self._inner = inner
        self.provider = provider
        self.component = component
        self.prompt_version = prompt_version
        self.messages = self

    def create(self, model: str, messages: list, system: str | None = None, **kwargs):
        t0 = time.perf_counter()
        record = {"kind": "llm", "component": self.component, "provider": self.provider, "model": model,
                  "prompt_version": self.prompt_version, "prompt_hash": prompt_hash(system),
                  "tools": len(kwargs.get("tools") or [])}
        try:
            r = self._inner.messages.create(model=model, messages=messages, system=system, **kwargs)
        except Exception as e:
            latency = time.perf_counter() - t0
            write({**record, "latency_s": round(latency, 4), "input_tokens": 0, "output_tokens": 0,
                   "cost_usd": cost_usd(self.provider, model, 0, 0, latency),
                   "status": "error", "error": f"{type(e).__name__}: {e}"[:300]})
            raise
        latency = time.perf_counter() - t0
        usage = getattr(r, "usage", None)
        tin = getattr(usage, "input_tokens", 0) or 0
        tout = getattr(usage, "output_tokens", 0) or 0
        # log the model that actually answered (an image request is routed to the vision model)
        record["model"] = getattr(r, "model", None) or model
        write({**record, "latency_s": round(latency, 4), "input_tokens": tin, "output_tokens": tout,
               "cost_usd": round(cost_usd(self.provider, model, tin, tout, latency), 8),
               "stop_reason": getattr(r, "stop_reason", None), "status": "ok", "error": None})
        return r


def read_records(limit: int | None = None) -> list[dict]:
    path = log_path()
    if path is None or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:] if limit else rows


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))
    return sorted_vals[i]


# Per component and model: calls, error rate, p50/p95 latency, tokens and cost.
def summary(records: list[dict] | None = None) -> dict:
    records = read_records() if records is None else records
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        key = (r.get("kind"), r.get("component"), r.get("model") or r.get("tool"))
        groups.setdefault(key, []).append(r)
    rows = []
    for (kind, component, name), rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        lat = sorted(float(r.get("latency_s") or 0) for r in rs)
        errors = sum(1 for r in rs if r.get("status") == "error")
        cost = sum(float(r.get("cost_usd") or 0) for r in rs)
        rows.append({"kind": kind, "component": component, "name": name, "calls": len(rs),
                     "errors": errors, "error_rate": errors / len(rs),
                     "latency_p50_s": _pct(lat, 0.5), "latency_p95_s": _pct(lat, 0.95),
                     "input_tokens": sum(int(r.get("input_tokens") or 0) for r in rs),
                     "output_tokens": sum(int(r.get("output_tokens") or 0) for r in rs),
                     "cost_usd": cost, "cost_per_call_usd": cost / len(rs),
                     "prompt_versions": sorted({r["prompt_version"] for r in rs if r.get("prompt_version")})})
    return {"total_records": len(records), "groups": rows}
