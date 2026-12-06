"""Bootstrap confidence intervals for the extraction systems on the held-out test split.

Reads the per-system results files, rebuilds each test receipt's correct/scored field counts from
the failure list and the field masks, and resamples receipts (the unit the table reports on).
Usage: python -m eval.extraction_ci --out results/extraction_ci_test.json
"""
import argparse
import json
import random
from pathlib import Path

from eval.metrics import FIELDS, load_masks
from eval.split import assign_split

DEFAULTS = {
    "ocr_rules": "results/extraction_cord_rules_v1.json",
    "ocr_llm": "results/extraction_cord_ocr_llm.json",
    "vlm": "results/extraction_cord_vlm.json",
}
PAIRS = [("vlm", "ocr_rules"), ("vlm", "ocr_llm"), ("ocr_rules", "ocr_llm")]


def per_receipt(path: str, name: str, masks: dict, test: list[str]) -> dict[str, tuple[int, int]]:
    failures: dict[str, list[str]] = {}
    for f in json.loads(Path(path).read_text())[name]["failures"]:
        failures.setdefault(f["file"], []).append(f["cause"])
    out = {}
    for s in test:
        scored = [f for f in FIELDS if f in masks[s]]
        causes = failures.get(s, [])
        if "schema_invalid_or_api_error" in causes:
            correct = 0
        else:
            correct = len(scored) - sum(1 for c in causes if c.startswith("wrong_") and c[6:] in scored)
        out[s] = (correct, len(scored))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/cord/meta")
    ap.add_argument("--out", default="results/extraction_ci_test.json")
    ap.add_argument("--boots", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    masks = load_masks(a.meta)
    test = sorted(s for s in masks if assign_split(s) == "test")
    data = {k: per_receipt(p, k, masks, test) for k, p in DEFAULTS.items() if Path(p).exists()}
    n = len(test)

    def macro(d, idx):
        return sum(d[test[i]][0] for i in idx) / sum(d[test[i]][1] for i in idx)

    rng = random.Random(a.seed)
    boots = [[rng.randrange(n) for _ in range(n)] for _ in range(a.boots)]

    def ci(vals):
        v = sorted(vals)
        return [round(100 * v[int(0.025 * a.boots)], 1), round(100 * v[int(0.975 * a.boots)], 1)]

    report = {"n_test": n, "boots": a.boots, "seed": a.seed, "macro_accuracy_pct": {}, "paired_difference_pct": {}}
    for k, d in data.items():
        report["macro_accuracy_pct"][k] = {"value": round(100 * macro(d, range(n)), 1),
                                           "ci95": ci([macro(d, b) for b in boots])}
    for x, y in PAIRS:
        if x in data and y in data:
            diff = [macro(data[x], b) - macro(data[y], b) for b in boots]
            report["paired_difference_pct"][f"{x}-{y}"] = {
                "value": round(100 * (macro(data[x], range(n)) - macro(data[y], range(n))), 1), "ci95": ci(diff)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
