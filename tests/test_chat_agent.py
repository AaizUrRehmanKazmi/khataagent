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
        if "outstanding" in result:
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


# chat-v2 fixes found on the dev split of the A4 benchmark

def _ledger_with(name, total="1180.00"):
    from datetime import date
    from app import ledger
    from app.schemas import ExtractedInvoice
    con = ledger.connect(":memory:")
    ledger.add_invoice(con, ExtractedInvoice.model_validate({
        "supplier": {"name": "Me"}, "customer": {"name": name}, "invoice_no": "A-1",
        "issue_date": "2026-09-01", "due_date": "2026-09-15",
        "line_items": [{"description": "Cement bag", "qty": 1, "unit_price": "1000", "amount": "1000"}],
        "subtotal": "1000", "tax": "180", "total": total}))
    return con, date(2026, 11, 30)


def test_typo_in_customer_name_still_finds_the_customer():
    con, today = _ledger_with("Ali Traders")
    out = tools.dispatch(con, "get_balance", {"customer": "Ali Tradres"}, today)
    assert out["customer"] == "Ali Traders" and out["outstanding"] == "1180.00"


def test_unknown_customer_gets_suggestions_not_an_amount():
    con, today = _ledger_with("Ali Traders")
    out = tools.dispatch(con, "get_balance", {"customer": "Faisal Motors"}, today)
    assert out["error"] == "customer_not_found" and "outstanding" not in out
    assert tools.dispatch(con, "get_balance", {"customer": "Ali Brothers"}, today)["did_you_mean"] == ["Ali Traders"]


def test_unknown_customer_summary_never_leaves_a_blank_to_fill():
    con, today = _ledger_with("Ali Traders")
    alone = tools.dispatch(con, "get_balance", {"customer": "Rehman Cloth House"}, today)
    assert alone["summary"] == ("There is no customer named Rehman Cloth House in the ledger. "
                                "No customer with a similar name exists either.")
    close = tools.dispatch(con, "get_balance", {"customer": "Ali Brothers"}, today)
    assert close["summary"].endswith("Did you mean Ali Traders?")


def test_balance_includes_code_computed_overdue_total():
    con, today = _ledger_with("Ali Traders")
    out = tools.dispatch(con, "get_balance", {"customer": "Ali Traders"}, today)
    assert out["overdue_total"] == "1180.00"   # due 15 Sep, so all of it is past due on 30 Nov


def test_chat_payment_is_only_a_proposal():
    con, today = _ledger_with("Ali Traders")
    out, err = tools.safe_dispatch(con, "record_payment", {"invoice_id": 1, "amount": "500", "confirmed": True}, today)
    assert err is None and out["status"] == "awaiting_owner_confirmation" and out["recorded"] is False
    assert con.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 0
    assert tools.safe_dispatch(con, "record_payment", {"invoice_id": 1, "amount": "5000"}, today)[0]["error"] == \
        "amount_exceeds_outstanding"
    assert tools.safe_dispatch(con, "record_payment", {"invoice_id": 99, "amount": "5"}, today)[0]["error"] == \
        "invoice_not_found"


def test_chat_endpoint_returns_payment_proposal_and_owner_confirms(tmp_path):
    from fastapi.testclient import TestClient
    from app.api import create_app
    from app import ledger
    con = ledger.connect(str(tmp_path / "k.db"))
    from app.schemas import ExtractedInvoice
    ledger.add_invoice(con, ExtractedInvoice.model_validate({
        "supplier": {"name": "Me"}, "customer": {"name": "Ali Traders"}, "invoice_no": "A-1",
        "issue_date": "2026-09-01", "due_date": "2026-09-15",
        "line_items": [{"description": "Cement bag", "qty": 1, "unit_price": "1000", "amount": "1000"}],
        "subtotal": "1000", "tax": "180", "total": "1180"}))
    con.commit()

    class Proposes:
        def __init__(self):
            self.messages, self.n = self, 0

        def create(self, **kw):
            self.n += 1
            if self.n == 1:
                return SimpleNamespace(stop_reason="tool_use", content=[_tool_use("record_payment",
                                       {"invoice_id": 1, "amount": "500", "confirmed": True})])
            return SimpleNamespace(stop_reason="end_turn", content=[_text("Waiting for your confirmation.")])

    client = Proposes()
    app = create_app(db_path=str(tmp_path / "k.db"), upload_dir=str(tmp_path),
                     chat_fn=lambda con, q, trace=None: tools.chat_turn(con, q, model="m", client=client, trace=trace))
    c = TestClient(app)
    body = c.post("/chat", json={"question": "Ali paid 500 on A-1"}).json()
    assert body["pending_payments"][0]["invoice_no"] == "A-1"
    assert c.get("/customers").status_code == 200
    assert c.post("/payments", json={"invoice_id": 1, "amount": "500"}).json()["outstanding"] in ("680", "680.00")


def test_tools_return_formatted_summary_and_requested_bucket():
    con, today = _ledger_with("Ali Traders")
    out = tools.dispatch(con, "get_balance", {"customer": "Ali Traders", "bucket": "61-90"}, today)
    assert out["summary"].startswith("Ali Traders owes PKR 1,180.00 in total")
    assert out["bucket_amount"] == "1180.00" and "61-90 days bucket: PKR 1,180.00" in out["summary"]
    assert tools.dispatch(con, "list_overdue", {"min_days": 30}, today)["summary"] == \
        "1 invoices are overdue by at least 30 days, totalling PKR 1,180.00."


def test_shortened_customer_name_matches_a_unique_prefix():
    con, today = _ledger_with("Bismillah Store")
    assert tools.dispatch(con, "get_balance", {"customer": "bsmillah"}, today)["customer"] == "Bismillah Store"


def test_model_sees_ageing_only_when_a_bucket_is_asked():
    full = {"customer": "A", "outstanding": "10", "ageing": {"current": "4"}, "summary": "A owes PKR 10.00"}
    assert "ageing" not in tools.model_view("get_balance", {"customer": "A"}, full)
    assert "ageing" in tools.model_view("get_balance", {"customer": "A", "bucket": "current"}, full)
