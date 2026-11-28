# Local open-source LLM backend through Ollama, behind the same interface as the
# Anthropic client (client.messages.create(...)), so the chat agent and the
# benchmarks run unchanged on a model that lives on the laptop.
#
# Select it with environment variables:
#   KHATA_LLM_PROVIDER=ollama           (default: anthropic)
#   KHATA_LOCAL_MODEL=qwen2.5:3b        (any Ollama model with tool support)
#   OLLAMA_HOST=http://127.0.0.1:11434
#
# Ollama's native /api/chat endpoint is used rather than its OpenAI-compatible one,
# because only the native endpoint lets us raise the context window (num_ctx),
# which the LLM-only baseline needs to fit the whole ledger in the prompt.
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import httpx

DEFAULT_LOCAL_MODEL = "qwen2.5:3b"


def provider() -> str:
    return os.getenv("KHATA_LLM_PROVIDER", "anthropic").lower()


# The client the rest of the app should use, picked by KHATA_LLM_PROVIDER.
def get_client():
    if provider() == "ollama":
        return OllamaClient()
    import anthropic
    return anthropic.Anthropic()


# The model name to pass for the chosen provider; a Claude model id is meaningless
# to Ollama, so the local provider always uses KHATA_LOCAL_MODEL.
def resolve_model(requested: str | None, default_api_model: str) -> str:
    if provider() == "ollama":
        return os.getenv("KHATA_LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
    return requested or default_api_model


def _block_get(block, key, default=None):
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


# Anthropic-style messages -> Ollama chat messages.
def to_ollama_messages(system: str | None, messages: list) -> list[dict]:
    out: list[dict] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        texts, calls = [], []
        for b in content:
            kind = _block_get(b, "type")
            if kind == "text":
                texts.append(_block_get(b, "text", ""))
            elif kind == "tool_use":
                calls.append({"function": {"name": _block_get(b, "name"),
                                           "arguments": dict(_block_get(b, "input") or {})}})
            elif kind == "tool_result":
                out.append({"role": "tool", "content": str(_block_get(b, "content", ""))})
        if texts or calls:
            msg = {"role": role, "content": "\n".join(texts)}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    return out


# Anthropic tool specs -> Ollama (OpenAI-style) function specs.
def to_ollama_tools(tools: list | None) -> list[dict] | None:
    if not tools:
        return None
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t["input_schema"]}} for t in tools]


# Ollama reply -> an object shaped like an Anthropic Message.
def from_ollama_response(data: dict) -> SimpleNamespace:
    msg = data.get("message", {})
    content = []
    text = (msg.get("content") or "").strip()
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    calls = msg.get("tool_calls") or []
    for i, c in enumerate(calls):
        fn = c.get("function", {})
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        content.append(SimpleNamespace(type="tool_use", id=f"call_{i}", name=fn.get("name", ""), input=args))
    usage = SimpleNamespace(input_tokens=data.get("prompt_eval_count", 0) or 0,
                            output_tokens=data.get("eval_count", 0) or 0)
    return SimpleNamespace(stop_reason="tool_use" if calls else "end_turn", content=content, usage=usage)


class OllamaClient:
    def __init__(self, host: str | None = None, num_ctx: int = 8192, timeout: float = 300.0):
        self.host = (host or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.messages = self

    def create(self, model: str, messages: list, max_tokens: int = 800, system: str | None = None,
               tools: list | None = None, **_ignored) -> SimpleNamespace:
        body = {"model": model, "messages": to_ollama_messages(system, messages), "stream": False,
                # temperature 0 keeps benchmark runs repeatable
                "options": {"num_ctx": self.num_ctx, "num_predict": max_tokens, "temperature": 0}}
        ollama_tools = to_ollama_tools(tools)
        if ollama_tools:
            body["tools"] = ollama_tools
        r = httpx.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        return from_ollama_response(r.json())
