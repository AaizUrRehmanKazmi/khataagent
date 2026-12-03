"""Download and convert CORD v2 (naver-clova-ix/cord-v2) receipts into
KhataAgent's ExtractedInvoice JSON + image format.

Usage:
  python -m eval.convert_cord --split test --limit 60 --out data/cord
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
    if not val:
        return Decimal("0")
    cleaned = re.sub(r"[^\d.\-]", "", str(val).replace(",", ""))
    if not cleaned or cleaned in {"-", ".", "-."}:
        return Decimal("0")
    try:
        d = Decimal(cleaned)
        return d if d >= 0 else Decimal("0")
    except InvalidOperation:
        return Decimal("0")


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
        qty = _parse_decimal(item.get("cnt")) or Decimal("1")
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
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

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
