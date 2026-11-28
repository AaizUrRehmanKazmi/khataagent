# Offline tests for the Ollama adapter: format conversion in both directions, and
# provider selection. No Ollama server is needed.
from types import SimpleNamespace

from app import llm_local, tools


def test_tool_specs_convert_to_ollama_functions():
    out = llm_local.to_ollama_tools(tools.TOOL_SPECS)
    assert [t["function"]["name"] for t in out] == [t["name"] for t in tools.TOOL_SPECS]
    assert out[0]["type"] == "function"
    assert out[0]["function"]["parameters"]["required"] == ["customer"]


def test_agent_conversation_converts_to_ollama_messages():
    assistant_blocks = [SimpleNamespace(type="tool_use", id="call_0", name="get_balance",
                                        input={"customer": "Ali Traders"})]
    msgs = [{"role": "user", "content": "How much does Ali Traders owe me?"},
            {"role": "assistant", "content": assistant_blocks},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_0",
                                          "content": '{"outstanding": "100.00"}'}]}]
    out = llm_local.to_ollama_messages("be exact", msgs)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[2]["tool_calls"][0]["function"] == {"name": "get_balance", "arguments": {"customer": "Ali Traders"}}
    assert out[3]["content"] == '{"outstanding": "100.00"}'


def test_tool_call_reply_becomes_tool_use_block():
    data = {"message": {"role": "assistant", "content": "",
                        "tool_calls": [{"function": {"name": "list_overdue", "arguments": {"min_days": 30}}}]},
            "prompt_eval_count": 120, "eval_count": 15}
    r = llm_local.from_ollama_response(data)
    assert r.stop_reason == "tool_use"
    assert r.content[0].type == "tool_use" and r.content[0].input == {"min_days": 30}
    assert r.usage.input_tokens == 120 and r.usage.output_tokens == 15


def test_string_arguments_are_parsed_and_text_reply_ends_turn():
    r = llm_local.from_ollama_response({"message": {"content": "", "tool_calls": [
        {"function": {"name": "get_balance", "arguments": '{"customer": "City Mart"}'}}]}})
    assert r.content[0].input == {"customer": "City Mart"}
    r = llm_local.from_ollama_response({"message": {"content": "You are owed PKR 5,000.00."}})
    assert r.stop_reason == "end_turn" and r.content[0].text == "You are owed PKR 5,000.00."


def test_provider_switch(monkeypatch):
    monkeypatch.setenv("KHATA_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("KHATA_LOCAL_MODEL", "qwen2.5:3b")
    assert isinstance(llm_local.get_client(), llm_local.OllamaClient)
    assert llm_local.resolve_model("claude-sonnet-5-5", "claude-sonnet-5-5") == "qwen2.5:3b"
    monkeypatch.setenv("KHATA_LLM_PROVIDER", "anthropic")
    assert llm_local.resolve_model(None, "claude-sonnet-5-5") == "claude-sonnet-5-5"
