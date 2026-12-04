# Local open-source LLM backend through Ollama, behind the same interface as the
# Anthropic client (client.messages.create(...)), so the chat agent and the
# benchmarks run unchanged on a model that lives on the laptop.
#
# Select it with environment variables:
#   KHATA_LLM_PROVIDER=ollama           (default: anthropic)
#   KHATA_LOCAL_MODEL=qwen2.5:3b        (any Ollama model with tool support)
#   KHATA_VISION_MODEL=qwen2.5vl:3b     (used automatically when a request has an image)
#   KHATA_OLLAMA_TIMEOUT=300            (seconds; a VLM call on a laptop CPU can take minutes)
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
DEFAULT_VISION_MODEL = "qwen2.5vl:3b"


# Raised with a message a person can act on (start Ollama, pull the model, ...),
# so callers can show it or route the item to human review instead of crashing.
# transient is True when trying again may succeed (server down, timeout, 5xx) and
# False when it cannot (model not installed, bad request).
class OllamaError(RuntimeError):
    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


def provider() -> str:
    return os.getenv("KHATA_LLM_PROVIDER", "anthropic").lower()


# The client the rest of the app should use, picked by KHATA_LLM_PROVIDER. It is
# wrapped so every call is logged (app/observability.py) with the calling component
# and its prompt version.
def get_client(component: str = "unknown", prompt_version: str = "v1"):
    from .observability import LoggedClient
    if provider() == "ollama":
        inner = OllamaClient()
    else:
        import anthropic
        inner = anthropic.Anthropic()
    return LoggedClient(inner, provider(), component, prompt_version)


# The model name to pass for the chosen provider; a Claude model id is meaningless
# to Ollama, so the local provider always uses KHATA_LOCAL_MODEL.
def resolve_model(requested: str | None, default_api_model: str) -> str:
    if provider() == "ollama":
        return os.getenv("KHATA_LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
    return requested or default_api_model


# The text model cannot read images, so any request that carries one goes to the
# vision model instead. This keeps callers such as the extractor provider-agnostic.
def vision_model() -> str:
    return os.getenv("KHATA_VISION_MODEL", DEFAULT_VISION_MODEL)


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
        texts, calls, images = [], [], []
        for b in content:
            kind = _block_get(b, "type")
            if kind == "text":
                texts.append(_block_get(b, "text", ""))
            elif kind == "image":
                # Anthropic image block {"source": {"type": "base64", "data": ...}};
                # Ollama takes the same base64 string in a per-message "images" list
                source = _block_get(b, "source") or {}
                if _block_get(source, "type") == "base64" and _block_get(source, "data"):
                    images.append(_block_get(source, "data"))
            elif kind == "tool_use":
                calls.append({"function": {"name": _block_get(b, "name"),
                                           "arguments": dict(_block_get(b, "input") or {})}})
            elif kind == "tool_result":
                out.append({"role": "tool", "content": str(_block_get(b, "content", ""))})
        if texts or calls or images:
            msg = {"role": role, "content": "\n".join(texts)}
            if calls:
                msg["tool_calls"] = calls
            if images:
                msg["images"] = images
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
    # model is the one Ollama actually ran, which differs from the requested one when an
    # image routed the call to the vision model
    return SimpleNamespace(stop_reason="tool_use" if calls else "end_turn", content=content, usage=usage,
                           model=data.get("model"))


class OllamaClient:
    def __init__(self, host: str | None = None, num_ctx: int = 8192, timeout: float | None = None):
        self.host = (host or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout if timeout is not None else float(os.getenv("KHATA_OLLAMA_TIMEOUT", "300"))
        self.messages = self

    def create(self, model: str, messages: list, max_tokens: int = 800, system: str | None = None,
               tools: list | None = None, format: str | dict | None = None, **_ignored) -> SimpleNamespace:
        msgs = to_ollama_messages(system, messages)
        if any(m.get("images") for m in msgs):
            model = vision_model()
        body = {"model": model, "messages": msgs, "stream": False,
                # temperature 0 keeps benchmark runs repeatable
                "options": {"num_ctx": self.num_ctx, "num_predict": max_tokens, "temperature": 0}}
        if format:
            body["format"] = format          # "json" makes Ollama return valid JSON only
        ollama_tools = to_ollama_tools(tools)
        if ollama_tools:
            body["tools"] = ollama_tools
        try:
            r = httpx.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        except httpx.ConnectError as e:
            raise OllamaError(f"Ollama is not reachable at {self.host}. Start it with 'ollama serve'.",
                              transient=True) from e
        except httpx.TimeoutException as e:
            raise OllamaError(f"Ollama did not answer within {self.timeout:.0f} s (model {model}).",
                              transient=True) from e
        if r.status_code == 404:
            raise OllamaError(f"Model '{model}' is not installed. Run 'ollama pull {model}'.")
        if r.status_code >= 400:
            raise OllamaError(f"Ollama returned HTTP {r.status_code}: {r.text[:200]}",
                              transient=r.status_code >= 500)
        return from_ollama_response(r.json())
