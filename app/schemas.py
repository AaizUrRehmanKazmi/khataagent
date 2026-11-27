"""Shared contract between extraction, validation, storage and chat tools.

Money is handled as Decimal everywhere; never float.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, Field


class Party(BaseModel):
    name: str
    tax_id: Optional[str] = None


class LineItem(BaseModel):
    description: str
    qty: Decimal = Decimal("1")
    unit_price: Decimal
    amount: Decimal


class ExtractedInvoice(BaseModel):
    """What the VLM / OCR+LLM must return (JSON-schema constrained)."""

    supplier: Party
    customer: Party
    invoice_no: str
    issue_date: date
    due_date: Optional[date] = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Decimal
    tax: Decimal = Decimal("0")
    total: Decimal
    currency: str = "PKR"


class ValidationIssue(BaseModel):
    rule: str
    message: str


class ValidationResult(BaseModel):
    ok: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
