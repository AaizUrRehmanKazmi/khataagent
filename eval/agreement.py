"""Inter-annotator agreement on the invoices two people labelled independently.

  python -m eval.agreement --a data --b data_b

Have a second person label ~20% of the invoices (at least 15 to 20) into a SEPARATE data dir
without looking at the first person's labels. Report the agreement table; where annotators
disagree, the label is ambiguous and a system cannot be expected to beat the humans there.
Resolve disagreements together, then fix the primary label.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.schemas import ExtractedInvoice

from .metrics import FIELDS, field_values, line_item_f1


def load_all(data_dir: str) -> dict[str, ExtractedInvoice]:
    out = {}
    for split in ("dev", "test"):
        for p in sorted((Path(data_dir) / split / "labels").glob("*.json")):
            out[p.stem] = ExtractedInvoice.model_validate(json.loads(p.read_text()))
    return out


def compare(a: dict[str, ExtractedInvoice], b: dict[str, ExtractedInvoice]) -> dict:
    common = sorted(set(a) & set(b))
    if not common:
        return {"n": 0}
    per_field = {f: 0 for f in FIELDS}
    li, exact, disagreements = [], 0, []
    for s in common:
        va, vb = field_values(a[s]), field_values(b[s])
        diff = [f for f in FIELDS if va[f] != vb[f]]
        f1 = line_item_f1(a[s], b[s])
        li.append(f1)
        for f in FIELDS:
            per_field[f] += va[f] == vb[f]
        if not diff and f1 == 1.0:
            exact += 1
        for f in diff:
            disagreements.append({"invoice": s, "field": f, "a": str(va[f]), "b": str(vb[f])})
        if f1 < 1.0:
            disagreements.append({"invoice": s, "field": "line_items", "f1": round(f1, 3)})
    n = len(common)
    return {"n": n, "field_agreement": {f: per_field[f] / n for f in FIELDS},
            "macro_field_agreement": sum(per_field.values()) / (n * len(FIELDS)),
            "line_item_f1": sum(li) / n, "fully_identical_records": exact / n,
            "disagreements": disagreements}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="results/agreement.json")
    x = ap.parse_args()
    r = compare(load_all(x.a), load_all(x.b))
    if not r["n"]:
        raise SystemExit("no invoices labelled by both annotators yet")
    print(f"{r['n']} invoices labelled by both")
    for f, v in r["field_agreement"].items():
        print(f"  {f:12} {v:.3f}")
    print(f"  macro field agreement {r['macro_field_agreement']:.3f} | line-item F1 {r['line_item_f1']:.3f} "
          f"| identical records {r['fully_identical_records']:.3f} | {len(r['disagreements'])} disagreements")
    Path(x.out).parent.mkdir(parents=True, exist_ok=True)
    Path(x.out).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
