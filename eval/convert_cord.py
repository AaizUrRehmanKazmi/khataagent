"""Download and convert CORD v2 (naver-clova-ix/cord-v2) receipts into
KhataAgent's ExtractedInvoice JSON + image format.

Usage:
  python -m eval.convert_cord --split test --limit 100 --out data/cord

Writes images/, labels/ and meta/. CORD labels only line items, subtotal, tax and total.
Supplier, customer, invoice number and dates are placeholders, and meta/<stem>.json lists
which fields are really labelled so eval.run_extraction --meta data/cord/meta scores only those.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx

from app.schemas import ExtractedInvoice, LineItem, Party

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def _parse_decimal(val: str | None) -> Decimal:
    """Parse a CORD rupiah amount. Rupiah has no decimals, so '.' and ',' are thousands
    separators: '60.000', '60,000' and 'Rp 60.000' are all 60000. A negative value
    (a discount line such as '-60.000') becomes 0, as before."""
    if not val:
        return Decimal("0")
    text = str(val).strip()
    digits = re.sub(r"\D", "", text)
    if text.startswith("-") or not digits:
        return Decimal("0")
    return Decimal(digits)


def _parse_qty(val: str | None) -> Decimal:
    """Quantities are small counts ('2', '2x'), occasionally '1.5' for weights."""
    if not val:
        return Decimal("0")
    text = re.sub(r"[^\d.,]", "", str(val))
    if re.fullmatch(r"\d+[.,]\d{1,2}", text):
        return Decimal(text.replace(",", "."))
    digits = re.sub(r"\D", "", text)
    return Decimal(digits) if digits else Decimal("0")


# Fields CORD never labels. The converter writes placeholders for them, and they are
# listed as absent in meta/<stem>.json so the scorer never counts them right or wrong.
ABSENT_ALWAYS = ["supplier", "customer", "invoice_no", "issue_date", "due_date"]


def fields_present(gt_parse: dict) -> list[str]:
    """Which scored fields this receipt really labels (as opposed to defaults we filled in)."""
    sub_block = gt_parse.get("sub_total", {})
    if isinstance(sub_block, list):
        sub_block = sub_block[0] if sub_block else {}
    total_block = gt_parse.get("total", {})
    if isinstance(total_block, list):
        total_block = total_block[0] if total_block else {}
    menu = gt_parse.get("menu", [])
    if isinstance(menu, dict):
        menu = [menu]
    present = []
    if any(isinstance(m, dict) and m.get("price") for m in menu):
        present.append("line_items")
    if _parse_decimal(sub_block.get("subtotal_price")) > 0:
        present.append("subtotal")
    if _parse_decimal(sub_block.get("tax_price")) > 0:
        present.append("tax")
    if _parse_decimal(total_block.get("total_price")) > 0:
        present.append("total")
    return present


def cord_to_invoice(gt_parse: dict, stem: str) -> ExtractedInvoice:
    """Map CORD v2 gt_parse JSON into ExtractedInvoice."""
    menu = gt_parse.get("menu", [])
    if isinstance(menu, dict):
        menu = [menu]

    line_items: list[LineItem] = []
    for item in menu:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("nm") or "Item").strip()[:120]
        qty = _parse_qty(item.get("cnt")) or Decimal("1")
        amt = _parse_decimal(item.get("price"))
        unit_price = (amt / qty).quantize(Decimal("0.01")) if qty > 0 else amt
        line_items.append(
            LineItem(description=desc, qty=qty, unit_price=unit_price, amount=amt)
        )

    sub_block = gt_parse.get("sub_total", {})
    if isinstance(sub_block, list):
        sub_block = sub_block[0] if sub_block else {}
    total_block = gt_parse.get("total", {})
    if isinstance(total_block, list):
        total_block = total_block[0] if total_block else {}

    subtotal = _parse_decimal(sub_block.get("subtotal_price"))
    tax = _parse_decimal(sub_block.get("tax_price"))
    total = _parse_decimal(total_block.get("total_price"))

    if subtotal == 0 and line_items:
        subtotal = sum((li.amount for li in line_items), Decimal("0"))
    if total == 0:
        total = subtotal + tax

    return ExtractedInvoice(
        supplier=Party(name="CORD Merchant"),
        customer=Party(name="Walk-in Customer"),
        invoice_no=stem.upper(),
        issue_date=date(2026, 1, 1),
        due_date=date(2026, 1, 31),
        line_items=line_items,
        subtotal=subtotal,
        tax=tax,
        total=total,
        currency="IDR",
    )


def fetch_cord(split: str, limit: int, out_dir: Path) -> int:
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    meta_dir = out_dir / "meta"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    offset = 0
    batch = 50
    with httpx.Client(timeout=60.0) as client:
        while saved < limit:
            n = min(batch, limit - saved)
            r = client.get(
                HF_ROWS_URL,
                params={
                    "dataset": "naver-clova-ix/cord-v2",
                    "config": "default",
                    "split": split,
                    "offset": offset,
                    "length": n,
                },
            )
            r.raise_for_status()
            rows = r.json().get("rows", [])
            if not rows:
                break
            for row_obj in rows:
                row = row_obj["row"]
                idx = row_obj["row_idx"]
                stem = f"cord_{split}_{idx:04d}"
                gt = json.loads(row["ground_truth"]).get("gt_parse", {})
                inv = cord_to_invoice(gt, stem)

                img_url = row["image"]["src"]
                img_resp = client.get(img_url)
                img_resp.raise_for_status()
                (img_dir / f"{stem}.png").write_bytes(img_resp.content)
                (lbl_dir / f"{stem}.json").write_text(inv.model_dump_json(indent=2))
                present = fields_present(gt)
                (meta_dir / f"{stem}.json").write_text(json.dumps(
                    {"source": "CORD v2 (public dataset)", "fields_present": present,
                     "fields_absent": ABSENT_ALWAYS + [f for f in ("subtotal", "tax") if f not in present]},
                    indent=2))
                saved += 1
            offset += len(rows)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", default="data/cord")
    a = ap.parse_args()
    n = fetch_cord(a.split, a.limit, Path(a.out))
    print(f"Converted {n} CORD {a.split} receipts to {a.out}/")


if __name__ == "__main__":
    main()
