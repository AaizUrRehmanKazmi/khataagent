"""Local labelling tool for invoice ground truth.

  python -m eval.label_tool --images data/images --data data --annotator aaiz
  python -m eval.label_tool --images data/images --data data_b --annotator rayyan   # 2nd annotator

Layout written:
  data/dev/labels/<stem>.json     data/test/labels/<stem>.json   (split = hash of file name)
  data/<split>/meta/<stem>.json   annotator, seconds spent, notes, provenance

Methodology notes (read these before labelling):
  * Default is a BLANK form. Pre-filling from a model is available (--prefill) but is a trap:
    annotators anchor on it, which inflates that model's accuracy. If you use it, the tool records
    what it pre-filled and which fields you changed, and you must disclose it in your report.
  * Labels record values AS PRINTED. If an invoice is genuinely inconsistent (its own total is wrong),
    tick "printed inconsistent" instead of fixing the numbers; the system should flag such invoices.
  * Binds to 127.0.0.1 only. Never label real customer data on a shared or public server.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.schemas import ExtractedInvoice
from app.validators import validate_invoice

from .metrics import FIELDS, field_values, line_item_f1
from .split import assign_split

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}
BLANK = {"supplier": {"name": "", "tax_id": None}, "customer": {"name": "", "tax_id": None},
         "invoice_no": "", "issue_date": "", "due_date": None, "line_items": [],
         "subtotal": "", "tax": "0", "total": "", "currency": "PKR"}

Prefill = Callable[[str], Optional[ExtractedInvoice]]


class SaveIn(BaseModel):
    label: ExtractedInvoice
    printed_inconsistent: bool = False
    notes: str = ""
    seconds: float = 0.0


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def index_images(images_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() in IMG_EXT:
            if p.stem in found:
                raise ValueError(f"two images share the name {p.stem!r}; rename one (labels are keyed by name)")
            found[p.stem] = p
    return found


def changed_fields(pre: ExtractedInvoice, final: ExtractedInvoice) -> list[str]:
    pv, fv = field_values(pre), field_values(final)
    out = [f for f in FIELDS if pv[f] != fv[f]]
    if line_item_f1(pre, final) < 1.0:
        out.append("line_items")
    return out


def create_label_app(images_dir: str, data_dir: str, annotator: str,
                     prefill: Prefill | None = None, prefill_name: str = "") -> FastAPI:
    images = index_images(Path(images_dir))
    data = Path(data_dir)
    annotator = "".join(ch for ch in annotator if ch.isalnum() or ch in "-_") or "anonymous"
    app = FastAPI(title="KhataAgent labelling")

    def label_path(stem): return data / assign_split(stem) / "labels" / f"{stem}.json"
    def meta_path(stem): return data / assign_split(stem) / "meta" / f"{stem}.json"
    def prefill_path(stem): return data / assign_split(stem) / "meta" / f"{stem}.prefill.json"

    def require(stem: str) -> Path:
        if stem not in images:               # only names found in the folder: no path traversal possible
            raise HTTPException(404, "unknown invoice")
        return images[stem]

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(Path(__file__).parent / "static" / "label.html")

    @app.get("/api/items")
    def items():
        rows = [{"stem": s, "split": assign_split(s), "labelled": label_path(s).exists()} for s in images]
        return {"annotator": annotator, "prefill": prefill_name or None, "items": rows,
                "done": sum(r["labelled"] for r in rows), "total": len(rows)}

    @app.get("/api/image/{stem}")
    def image(stem: str):
        return FileResponse(require(stem))

    @app.get("/api/label/{stem}")
    def get_label(stem: str):
        img = require(stem)
        lp = label_path(stem)
        if lp.exists():
            meta = json.loads(meta_path(stem).read_text()) if meta_path(stem).exists() else {}
            return {"source": "saved", "label": json.loads(lp.read_text()), "meta": meta}
        if prefill is not None:
            pp = prefill_path(stem)
            if pp.exists():
                return {"source": f"prefill:{prefill_name}", "label": json.loads(pp.read_text())}
            inv = prefill(str(img))
            if inv is not None:
                _atomic_write(pp, inv.model_dump_json(indent=2))
                return {"source": f"prefill:{prefill_name}", "label": json.loads(inv.model_dump_json())}
        return {"source": "blank", "label": BLANK}

    @app.post("/api/label/{stem}")
    def save_label(stem: str, body: SaveIn):
        require(stem)
        res = validate_invoice(body.label, date.today())
        if not res.ok and not body.printed_inconsistent:
            raise HTTPException(422, {"issues": [i.model_dump() for i in res.issues],
                                      "hint": "Fix typos, or tick 'printed inconsistent' if the invoice itself is wrong."})
        meta = {"annotator": annotator, "seconds": round(body.seconds, 1), "notes": body.notes[:1000],
                "printed_inconsistent": body.printed_inconsistent, "validation_issues_at_save":
                [i.model_dump() for i in res.issues], "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "prefilled_from": None, "fields_changed_from_prefill": None}
        pp = prefill_path(stem)
        if pp.exists():
            pre = ExtractedInvoice.model_validate(json.loads(pp.read_text()))
            meta["prefilled_from"] = prefill_name
            meta["fields_changed_from_prefill"] = changed_fields(pre, body.label)
        _atomic_write(label_path(stem), body.label.model_dump_json(indent=2))
        _atomic_write(meta_path(stem), json.dumps(meta, indent=2))
        return {"saved": True, "split": assign_split(stem)}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--prefill", choices=["vlm", "ocr_llm", "ocr_rules"],
                    help="OPTIONAL and biasing: pre-fill the form from a system (see module docstring)")
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    pre = None
    if a.prefill:
        from app.extractor import SYSTEMS
        fn = SYSTEMS[a.prefill]
        pre = lambda path: fn(path)[0]
        print(f"WARNING: pre-filling from {a.prefill}. Verify every field against the image, "
              "and disclose this in your report: it can inflate that system's measured accuracy.")
    import uvicorn
    uvicorn.run(create_label_app(a.images, a.data, a.annotator, pre, a.prefill or ""),
                host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
