# Offline tests for the chat agent loop and the agent mode of the balance benchmark.
# A fake client stands in for the Anthropic API, so no key or network is needed.
import json
from decimal import Decimal
from types import SimpleNamespace

from app import tools
from eval import balance_benchmark as bb


def _tool_use(name, args, id_="t1"):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=args)


def _text(s):
    return SimpleNamespace(type="text", text=s)


# Plays the model: calls the tool the test asks for, then repeats the number the
# tool returned, the way a well-behaved model is supposed to.
class FakeClient:
    def __init__(self, pick):
        self.pick = pick
        self.messages = self

    def create(self, model, max_tokens, system, tools, messages):
        last = messages[-1]["content"]
        if isinstance(last, str):
            name, args = self.pick(last)
            return SimpleNamespace(stop_reason="tool_use", content=[_tool_use(name, args)])
        result = json.loads(last[0]["content"])
        if "outstanding" in result and "ageing" in result:
            value = result["outstanding"]
        else:
            value = result.get("total_outstanding")
        return SimpleNamespace(stop_reason="end_turn", content=[_text(f"The answer is PKR {value}.")])


def _pick(question):
    if "owe" in question:
        name = question.split("does ")[1].split(" owe")[0]
        return "get_balance", {"customer": name}
    return "list_overdue", {"min_days": 30}


def test_trace_records_each_tool_call():
    con = bb.build_ledger()
    trace = []
    reply = tools.chat_turn(con, "How much does Ali Traders owe me?", today=bb.TODAY,
                            client=FakeClient(_pick), trace=trace)
    assert [c["name"] for c in trace] == ["get_balance"]
    assert trace[0]["result"]["outstanding"] in reply


def test_list_overdue_returns_count_and_total_from_code():
    con = bb.build_ledger()
    out = tools.dispatch(con, "list_overdue", {"min_days": 30}, bb.TODAY)
    assert out["count"] == len(out["overdue"])
    assert Decimal(out["total_outstanding"]) == sum(Decimal(x["outstanding"]) for x in out["overdue"])


def test_numbers_in_strips_thousands_separators():
    assert bb.numbers_in("You are owed PKR 1,250,000.50 on 3 invoices") == [Decimal("1250000.50"), Decimal("3")]


def test_agent_scoring_separates_tool_args_and_answer():
    con = bb.build_ledger()
    qs = [{"type": "balance", "q": "How much does Ali Traders owe me?", "tool": "get_balance",
           "args": {"customer": "Ali Traders"},
           "gold": bb.answer_with_tools(con, {"type": "balance", "tool": "get_balance",
                                              "args": {"customer": "Ali Traders"}})},
          {"type": "overdue_min", "q": "What is the total outstanding on invoices overdue 60+ days?",
           "tool": "list_overdue", "args": {"min_days": 60}, "gold": "1"}]
    res = bb.score_agent(con, qs, client=FakeClient(_pick))
    first, second = res["rows"]
    assert first["tool_ok"] and first["args_ok"] and first["answer_ok"]
    # the fake always asks for 30 days, so the tool is right but the arguments are wrong
    assert second["tool_ok"] and not second["args_ok"] and not second["answer_ok"]
    assert res["tool_selection_acc"] == 1.0 and res["tool_args_acc"] == 0.5


def test_api_errors_are_counted_not_raised():
    class Broken:
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kw):
            raise RuntimeError("no network")

    con = bb.build_ledger()
    res = bb.score_agent(con, [{"type": "balance", "q": "How much does Ali Traders owe me?",
                                "tool": "get_balance", "args": {"customer": "Ali Traders"}, "gold": "0"}],
                         client=Broken())
    assert res["errors"] == 1 and res["answer_exact_match"] == 0.0
