"""Render the two invoices used in the extraction demo: one clean, one whose printed total is 5,000 too high.

Usage: python scripts/make_demo_invoices.py [--out demo_invoices]
The second one passes extraction but fails the total check, so it lands in the review queue.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.injection_images import gold_invoice, render  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_invoices")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clean = gold_invoice(0).model_copy(update={"invoice_no": "DEMO-001"})
    bad = gold_invoice(1).model_copy(update={"invoice_no": "DEMO-002"})
    bad = bad.model_copy(update={"total": bad.total + 5000})
    render(clean, "", out / "demo_clean.png")
    render(bad, "", out / "demo_bad_total.png")
    print(f"clean total {clean.total}; bad total {bad.total} (sum of lines + tax is {bad.subtotal + bad.tax})")
    print(f"wrote {out}/demo_clean.png and {out}/demo_bad_total.png")


if __name__ == "__main__":
    main()
