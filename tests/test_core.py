from datetime import date
from decimal import Decimal

import pytest

from app import ledger, tools
from app.schemas import ExtractedInvoice, LineItem, Party
from app.validators import validate_invoice

TODAY = date(2026, 12, 1)


def make(no="A-1", cust="Ali Traders", qty=2, price=100, tax="36.00", total=None, issue=date(2026, 10, 1),
         due=date(2026, 10, 31)):
    amt = Decimal(qty * price)
    t = Decimal(total) if total is not None else amt + Decimal(tax)
    return ExtractedInvoice(supplier=Party(name="Shop"), customer=Party(name=cust), invoice_no=no,
                            issue_date=issue, due_date=due,
                            line_items=[LineItem(description="Cement bag", qty=Decimal(qty),
                                                 unit_price=Decimal(price), amount=amt)],
                            subtotal=amt, tax=Decimal(tax), total=t)


def test_valid_invoice_passes():
    assert validate_invoice(make(), TODAY).ok


def test_wrong_total_caught():
    r = validate_invoice(make(total="999"), TODAY)
    assert not r.ok and any(i.rule == "total" for i in r.issues)


def test_line_amount_mismatch_caught():
    inv = make()
    inv.line_items[0].amount = Decimal("1")
    assert any(i.rule == "line_amount" for i in validate_invoice(inv, TODAY).issues)


def test_date_rules():
    inv = make(issue=date(2027, 1, 1), due=date(2026, 12, 1))
    rules = {i.rule for i in validate_invoice(inv, TODAY).issues}
    assert {"issue_date_future", "due_before_issue"} <= rules


@pytest.fixture
def con():
    return ledger.connect()


def test_duplicate_blocked(con):
    ledger.add_invoice(con, make())
    with pytest.raises(ledger.DuplicateInvoice):
        ledger.add_invoice(con, make())


def test_entity_resolution_merges_name_variants(con):
    ledger.add_invoice(con, make(no="1", cust="Ali Traders"))
    ledger.add_invoice(con, make(no="2", cust="M/s Ali Trader (Pvt) Ltd"))
    assert con.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 1


def test_different_customers_not_merged(con):
    ledger.add_invoice(con, make(no="1", cust="Ali Traders"))
    ledger.add_invoice(con, make(no="2", cust="Khan Enterprises"))
    assert con.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 2


def test_balance_and_ageing_exact(con):
    iid = ledger.add_invoice(con, make(no="1"))          # total 236, due 2026-10-31 -> 31 days overdue
    ledger.record_payment(con, iid, Decimal("36"), date(2026, 11, 1))
    cid = ledger.resolve_customer(con, "Ali Traders", create=False)
    b = ledger.customer_balance(con, cid, TODAY)
    assert b["outstanding"] == Decimal("200.00") or b["outstanding"] == Decimal("200")
    assert b["ageing"]["31-60"] == b["outstanding"]


def test_paid_invoice_not_overdue(con):
    iid = ledger.add_invoice(con, make(no="1"))
    ledger.record_payment(con, iid, Decimal("236"), date(2026, 11, 1))
    assert ledger.overdue_invoices(con, TODAY) == []


def test_tools_dispatch_balance_and_confirmation(con):
    iid = ledger.add_invoice(con, make(no="1"))
    r = tools.dispatch(con, "get_balance", {"customer": "Ali Traders"}, TODAY)
    assert Decimal(r["outstanding"]) == Decimal("236")
    assert tools.dispatch(con, "record_payment",
                          {"invoice_id": iid, "amount": "10", "confirmed": False}, TODAY)["error"]
    assert tools.dispatch(con, "get_balance", {"customer": "Nobody"}, TODAY)["error"] == "customer_not_found"
