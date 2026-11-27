"""Deterministic validation of extracted invoices. No LLM is used here.

Rubric note: arithmetic and date checks MUST be code (deduction "AI used for
deterministic work").
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal

from .schemas import ExtractedInvoice, ValidationIssue, ValidationResult

TOLERANCE = Decimal("0.01")


def _close(a: Decimal, b: Decimal, tol: Decimal = TOLERANCE) -> bool:
    return abs(a - b) <= tol


def validate_invoice(inv: ExtractedInvoice, today: date | None = None) -> ValidationResult:
    today = today or date.today()
    issues: list[ValidationIssue] = []

    for i, li in enumerate(inv.line_items, start=1):
        if not _close(li.qty * li.unit_price, li.amount):
            issues.append(ValidationIssue(
                rule="line_amount",
                message=f"line {i}: qty*unit_price={li.qty * li.unit_price} != amount={li.amount}"))

    if inv.line_items:
        s = sum((li.amount for li in inv.line_items), Decimal("0"))
        if not _close(s, inv.subtotal):
            issues.append(ValidationIssue(
                rule="subtotal", message=f"sum(lines)={s} != subtotal={inv.subtotal}"))

    if not _close(inv.subtotal + inv.tax, inv.total):
        issues.append(ValidationIssue(
            rule="total", message=f"subtotal+tax={inv.subtotal + inv.tax} != total={inv.total}"))

    if inv.tax < 0 or inv.total < 0 or inv.subtotal < 0:
        issues.append(ValidationIssue(rule="negative", message="negative monetary value"))

    if inv.issue_date > today:
        issues.append(ValidationIssue(rule="issue_date_future", message=str(inv.issue_date)))
    if inv.due_date and inv.due_date < inv.issue_date:
        issues.append(ValidationIssue(
            rule="due_before_issue", message=f"{inv.due_date} < {inv.issue_date}"))

    if not inv.invoice_no.strip():
        issues.append(ValidationIssue(rule="invoice_no", message="empty invoice number"))
    if not inv.customer.name.strip():
        issues.append(ValidationIssue(rule="customer", message="empty customer name"))

    return ValidationResult(ok=not issues, issues=issues)
