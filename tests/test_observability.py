# Rubric C6: model and tool calls are logged with model, prompt version, latency,
# tokens, cost and errors, and summarised for /llm-stats.
from datetime import date
from types import SimpleNamespace

import pytest

from app import ledger, observability
from app.tools import CHAT_PROMPT_VERSION, chat_turn


class _Inner:
    def __init__(self, replies=None, fail=None):
        self.replies, self.fail = list(replies or []), fail
        self.messages = self

    def create(self, **kwargs):
        if self.fail:
            raise self.fail
        return self.replies.pop(0)


def _reply(stop, content, tin=100, tout=20):
    return SimpleNamespace(stop_reason=stop, content=content,
                           usage=SimpleNamespace(input_tokens=tin, output_tokens=tout))


def test_successful_call_is_logged_with_model_prompt_tokens_and_cost():
    client = observability.LoggedClient(_Inner([_reply("end_turn", [])]), "anthropic", "chat", "chat-v1")
    client.messages.create(model="claude-sonnet-5-5", messages=[], system="be exact", max_tokens=10)
    [rec] = observability.read_records()
    assert rec["kind"] == "llm" and rec["component"] == "chat" and rec["model"] == "claude-sonnet-5-5"
    assert rec["prompt_version"] == "chat-v1" and rec["prompt_hash"] == observability.prompt_hash("be exact")
    assert rec["input_tokens"] == 100 and rec["output_tokens"] == 20 and rec["status"] == "ok"
    assert rec["cost_usd"] == pytest.approx((100 * 3.00 + 20 * 15.00) / 1_000_000)


def test_failed_call_is_logged_and_still_raised():
    client = observability.LoggedClient(_Inner(fail=RuntimeError("Ollama is not reachable")), "ollama",
                                        "extraction", "v1")
    with pytest.raises(RuntimeError):
        client.messages.create(model="qwen2.5vl:3b", messages=[])
    [rec] = observability.read_records()
    assert rec["status"] == "error" and "not reachable" in rec["error"] and rec["provider"] == "ollama"


def test_local_model_cost_is_machine_time(monkeypatch):
    monkeypatch.setenv("KHATA_LOCAL_COST_PER_HOUR", "0.36")
    assert observability.cost_usd("ollama", "qwen2.5:3b", 5000, 500, 10.0) == pytest.approx(0.001)
    monkeypatch.delenv("KHATA_LOCAL_COST_PER_HOUR")
    assert observability.cost_usd("ollama", "qwen2.5:3b", 5000, 500, 10.0) == 0.0


def test_chat_turn_logs_model_and_tool_calls_under_one_trace():
    con = ledger.connect(":memory:")
    tool_use = SimpleNamespace(type="tool_use", id="t1", name="list_overdue", input={"min_days": 30})
    text = SimpleNamespace(type="text", text="Nothing is overdue.")
    inner = _Inner([_reply("tool_use", [tool_use]), _reply("end_turn", [text])])
    client = observability.LoggedClient(inner, "ollama", "chat", CHAT_PROMPT_VERSION)
    chat_turn(con, "Who is 30+ days overdue?", today=date(2026, 11, 30), model="qwen2.5:3b", client=client)
    recs = observability.read_records()
    assert [r["kind"] for r in recs] == ["llm", "tool", "llm"]
    assert recs[1]["tool"] == "list_overdue" and recs[1]["status"] == "ok"
    assert recs[0]["prompt_version"] == CHAT_PROMPT_VERSION
    assert recs[0]["trace_id"] and len({r["trace_id"] for r in recs}) == 1


def test_summary_reports_error_rate_and_percentiles():
    recs = [{"kind": "llm", "component": "chat", "model": "m", "latency_s": s, "status": st,
             "cost_usd": 0.001, "input_tokens": 10, "output_tokens": 2, "prompt_version": "chat-v1"}
            for s, st in [(1.0, "ok"), (2.0, "ok"), (3.0, "ok"), (10.0, "error")]]
    [g] = observability.summary(recs)["groups"]
    assert g["calls"] == 4 and g["errors"] == 1 and g["error_rate"] == 0.25
    assert g["latency_p50_s"] in (2.0, 3.0) and g["latency_p95_s"] == 10.0
    assert g["cost_per_call_usd"] == pytest.approx(0.001) and g["prompt_versions"] == ["chat-v1"]


def test_llm_stats_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import create_app
    observability.write({"kind": "llm", "component": "chat", "model": "qwen2.5:3b", "latency_s": 1.5,
                         "status": "ok", "cost_usd": 0.0})
    body = TestClient(create_app(db_path=":memory:")).get("/llm-stats").json()
    assert body["total_records"] == 1 and body["groups"][0]["name"] == "qwen2.5:3b"
    assert len(body["recent"]) == 1


def test_logging_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("KHATA_LLM_LOG", "")
    observability.write({"kind": "llm"})
    assert observability.read_records() == []


def test_log_records_the_model_that_actually_answered():
    reply = _reply("end_turn", [])
    reply.model = "qwen2.5vl:3b"
    client = observability.LoggedClient(_Inner([reply]), "ollama", "extraction", "v1")
    client.messages.create(model="qwen2.5:3b", messages=[])
    assert observability.read_records()[0]["model"] == "qwen2.5vl:3b"
