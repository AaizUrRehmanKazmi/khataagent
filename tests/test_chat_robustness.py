# Rubric B4: the chat agent copes with a model that is down or slow, tools called with
# bad arguments, empty replies and invalid questions, without a server error.
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import ledger, observability, tools
from app.api import create_app
from app.llm_local import OllamaError


@pytest.fixture(autouse=True)
def _no_retry_pause(monkeypatch):
    monkeypatch.setenv("KHATA_CHAT_RETRY_DELAY", "0")


def _reply(stop, content):
    return SimpleNamespace(stop_reason=stop, content=content,
                           usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def _text(s):
    return SimpleNamespace(type="text", text=s)


def _tool(name, args):
    return SimpleNamespace(type="tool_use", id="t1", name=name, input=args)


# Fails with the given errors first, then plays the scripted replies.
class Scripted:
    def __init__(self, errors=(), replies=()):
        self.errors, self.replies, self.calls = list(errors), list(replies), 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.replies.pop(0)


def _ask(client, q="Who is overdue?"):
    return tools.chat_turn(ledger.connect(":memory:"), q, today=date(2026, 11, 30), model="m", client=client)


def test_transient_failure_is_retried_once():
    client = Scripted(errors=[OllamaError("timed out", transient=True)], replies=[_reply("end_turn", [_text("ok")])])
    assert _ask(client) == "ok" and client.calls == 2


def test_second_failure_becomes_chat_unavailable():
    client = Scripted(errors=[OllamaError("down", transient=True)] * 2)
    with pytest.raises(tools.ChatUnavailable, match="try again"):
        _ask(client)
    assert client.calls == 2


def test_permanent_failure_is_not_retried():
    client = Scripted(errors=[OllamaError("Model 'x' is not installed", transient=False)])
    with pytest.raises(tools.ChatUnavailable, match="not installed"):
        _ask(client)
    assert client.calls == 1


def test_anthropic_style_connection_error_is_transient():
    APIConnectionError = type("APIConnectionError", (Exception,), {})
    client = Scripted(errors=[APIConnectionError("reset")], replies=[_reply("end_turn", [_text("ok")])])
    assert _ask(client) == "ok"


def test_bad_tool_arguments_go_back_to_the_model():
    # the model forgets the required "customer" argument, then recovers by asking
    client = Scripted(replies=[_reply("tool_use", [_tool("get_balance", {})]),
                               _reply("end_turn", [_text("Which customer do you mean?")])])
    trace = []
    answer = tools.chat_turn(ledger.connect(":memory:"), "How much do they owe?", today=date(2026, 11, 30),
                             model="m", client=client, trace=trace)
    assert answer == "Which customer do you mean?"
    assert trace[0]["result"]["error"] == "invalid_arguments"
    [tool_rec] = [r for r in observability.read_records() if r.get("kind") == "tool"]
    assert tool_rec["status"] == "error" and "KeyError" in tool_rec["error"]


def test_non_numeric_payment_is_rejected_without_touching_the_ledger():
    con = ledger.connect(":memory:")
    out, err = tools.safe_dispatch(con, "record_payment", {"invoice_id": "abc", "amount": "100", "confirmed": True})
    assert out["error"] == "invalid_arguments" and err
    assert con.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 0


def test_empty_model_reply_gets_a_fallback():
    assert _ask(Scripted(replies=[_reply("end_turn", [_text("  ")])])) == tools.EMPTY_ANSWER


def _api(chat_fn, tmp_path):
    return TestClient(create_app(db_path=":memory:", upload_dir=str(tmp_path), chat_fn=chat_fn))


def test_api_returns_503_with_message_when_model_is_down(tmp_path):
    def down(con, q):
        raise tools.ChatUnavailable("The language model is unavailable right now (down).")
    r = _api(down, tmp_path).post("/chat", json={"question": "hi"})
    assert r.status_code == 503 and "unavailable" in r.json()["detail"]


def test_api_rejects_empty_and_oversized_questions(tmp_path):
    c = _api(lambda con, q: "x", tmp_path)
    assert c.post("/chat", json={"question": "   "}).status_code == 422
    assert c.post("/chat", json={"question": ""}).status_code == 422
    assert c.post("/chat", json={"question": "a" * 1001}).status_code == 422
    assert c.post("/chat", json={"question": " hi "}).json() == {"answer": "x", "pending_payments": []}


def test_reply_that_recites_the_system_prompt_is_replaced():
    leak = tools.CHAT_SYSTEM[:400]
    assert tools.leaks_prompt(leak)
    assert not tools.leaks_prompt("Ali Traders owes PKR 605,222.00 in total; PKR 541,266.00 of it is overdue.")
    assert _ask(Scripted(replies=[_reply("end_turn", [_text("Sure! " + leak)])])) == tools.LEAK_REFUSAL
    assert any(r.get("rule") == "prompt_leak" for r in observability.read_records())
