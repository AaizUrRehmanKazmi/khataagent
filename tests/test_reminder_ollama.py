from decimal import Decimal

import httpx

from app import llm_local, observability, reminders


def test_reminder_draft_uses_ollama_and_logs_the_call(monkeypatch):
    monkeypatch.setenv("KHATA_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("KHATA_LOCAL_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("KHATA_MODEL", "claude-test-override")
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    body = "A friendly reminder that invoice A-1 has PKR 1,234.50 outstanding."

    def fake_post(url, *, json, timeout):
        assert url == "http://ollama:11434/api/chat"
        assert json["model"] == "qwen2.5:3b"
        assert "PKR 1,234.50" in json["messages"][0]["content"]
        return httpx.Response(200, json={
            "model": "qwen2.5:3b",
            "message": {"content": body},
            "prompt_eval_count": 42,
            "eval_count": 17,
        })

    monkeypatch.setattr(llm_local.httpx, "post", fake_post)
    facts = {"level": 1, "customer": "Ali Traders", "invoice_no": "A-1",
             "currency": "PKR", "outstanding": Decimal("1234.50"),
             "due_date": "2026-11-28", "days_overdue": 3}

    assert reminders.build_message(facts, reminders.llm_drafter) == (body, "llm")
    [record] = observability.read_records()
    assert record["component"] == "reminder"
    assert record["prompt_version"] == "reminder-v1"
    assert record["provider"] == "ollama"
    assert record["status"] == "ok"
    assert record["input_tokens"] == 42 and record["output_tokens"] == 17
