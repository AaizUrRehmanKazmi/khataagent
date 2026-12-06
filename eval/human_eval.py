# Human evaluation of generated text (rubric D6): chat answers and reminder drafts are
# rated by every team member against the same criteria, and agreement is reported.
#
# 1. Make one rating sheet per rater (same items, same order, model labels hidden):
#      python -m eval.human_eval sheet --raters aaiz rasheed mabdullah \
#          [--reminders results/reminder_drafts.json]
#    Reminder drafts are a JSON list of {"id", "facts", "draft"}, where facts is the
#    ledger data the draft must match (customer, invoice number, amount, due date).
# 2. Each rater fills in the three rating columns of human_eval/sheet_<name>.csv alone,
#    without looking at the others' sheets.
# 3. Compute agreement and compare the humans with the automatic scorer:
#      python -m eval.human_eval agree --out results/human_eval.json
#
# Criteria (written at the top of every sheet):
#   correct   1 if the answer gives the right fact for the question (for a reminder:
#             right customer, invoice, amount and due date), else 0
#   grounded  1 if every figure in the text appears in the facts column, else 0
#   clarity   1 = confusing or rude, 2 = understandable, 3 = clear and polite
from __future__ import annotations

import argparse
import csv
import json
import random
from itertools import combinations
from pathlib import Path

SHEETS = Path("human_eval")
CRITERIA = {"correct": [0, 1], "grounded": [0, 1], "clarity": [1, 2, 3]}
INSTRUCTIONS = ("Rate each row alone. correct: 1 = right fact for the question, 0 = wrong. "
                "grounded: 1 = every figure appears in the facts column, 0 = a figure does not. "
                "clarity: 1 = confusing or rude, 2 = understandable, 3 = clear and polite.")


def _chat_items(n: int, seed: int) -> list[dict]:
    rows = []
    for f in ("results/chat_v2_test_agent_qwen2.5-3b.json", "results/chat_v2_test_agent_llama3.2-3b.json"):
        p = Path(f)
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            rows += [{**r, "system": d["model"]} for r in d["rows"] if r["reply"]]
    rng = random.Random(seed)
    # half the sample from automatic failures, so the raters see both kinds and the
    # automatic scorer can be checked where it matters
    bad = [r for r in rows if not r["answer_ok"]]
    good = [r for r in rows if r["answer_ok"]]
    pick = rng.sample(bad, min(len(bad), n // 2))
    pick += rng.sample(good, n - len(pick))
    rng.shuffle(pick)
    return [{"item": f"chat-{i + 1:02d}", "component": "chat", "source_id": r["id"], "system": r["system"],
             "auto_correct": int(r["answer_ok"]), "input": r["q"], "facts": _facts(r),
             "output": r["reply"]} for i, r in enumerate(pick)]


# The benchmark ledger is seeded, so each tool call is replayed to show the raters the
# exact figures the model was given (its summary, or the error it got back).
def _facts(r: dict) -> str:
    from app import tools
    from eval import chat_benchmark as cb
    con = cb.build_ledger()
    parts = []
    for c in r["tools_called"]:
        out, _ = tools.safe_dispatch(con, c["name"], dict(c["args"]), cb.TODAY)
        if "summary" in out:
            parts.append(out["summary"])
        elif "results" in out:
            parts.append("search found: " + ", ".join(f"{x['invoice_no']} ({x['customer']})" for x in out["results"]))
        else:
            parts.append(json.dumps({k: v for k, v in out.items() if k != "overdue"}))
    return " | ".join(parts) or "no tool was called"


def _reminder_items(path: str | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    drafts = json.loads(Path(path).read_text(encoding="utf-8"))
    return [{"item": f"reminder-{i + 1:02d}", "component": "reminder", "source_id": d["id"], "system": d.get("system", ""),
             "auto_correct": "", "input": "payment reminder", "facts": json.dumps(d["facts"], ensure_ascii=False),
             "output": d["draft"]} for i, d in enumerate(drafts)]


def make_sheets(raters: list[str], n_chat: int, reminders: str | None, seed: int = 41) -> None:
    items = _chat_items(n_chat, seed) + _reminder_items(reminders)
    SHEETS.mkdir(exist_ok=True)
    # the key keeps which system produced each item; raters only get the sheet
    (SHEETS / "key.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in raters:
        with (SHEETS / f"sheet_{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([INSTRUCTIONS])
            w.writerow(["item", "component", "input", "facts", "output", *CRITERIA])
            for it in items:
                w.writerow([it["item"], it["component"], it["input"], it["facts"], it["output"], "", "", ""])
    print(f"wrote {len(items)} items to {len(raters)} sheets in {SHEETS}/")


def read_sheet(path: Path) -> dict[str, dict[str, int]]:
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    head, out = rows[0], {}
    for r in rows[1:]:
        rec = dict(zip(head, r))
        vals = {}
        for c in CRITERIA:
            v = (rec.get(c) or "").strip()
            if v:
                vals[c] = int(v)
        out[rec["item"]] = vals
    return out


def cohen_kappa(a: list[int], b: list[int], labels: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(table: list[list[int]], labels: list[int]) -> float:
    # table: one row per item, one rating per rater
    n_items, n_raters = len(table), len(table[0]) if table else 0
    if n_items == 0 or n_raters < 2:
        return float("nan")
    counts = [[row.count(l) for l in labels] for row in table]
    p_j = [sum(c[j] for c in counts) / (n_items * n_raters) for j in range(len(labels))]
    p_i = [(sum(x * x for x in c) - n_raters) / (n_raters * (n_raters - 1)) for c in counts]
    pbar, pe = sum(p_i) / n_items, sum(p * p for p in p_j)
    return 1.0 if pe == 1 else (pbar - pe) / (1 - pe)


def _majority(row: list, labels: list):
    counts = sorted(((row.count(l), l) for l in labels), reverse=True)
    if counts[0][0] == 0 or (len(counts) > 1 and counts[0][0] == counts[1][0]):
        return None
    return counts[0][1]


def agreement(sheets: dict[str, dict], key: list[dict]) -> dict:
    names = sorted(sheets)
    out: dict = {"raters": names, "n_items": len(key), "criteria": {}}
    for c, labels in CRITERIA.items():
        items = [k["item"] for k in key if all(c in sheets[n].get(k["item"], {}) for n in names)]
        table = [[sheets[n][i][c] for n in names] for i in items]
        pairs = {f"{x} vs {y}": round(cohen_kappa([sheets[x][i][c] for i in items],
                                                  [sheets[y][i][c] for i in items], labels), 3)
                 for x, y in combinations(names, 2)}
        exact = sum(len(set(row)) == 1 for row in table) / len(table) if table else float("nan")
        # majority label per item, used as the human reference; a tie (two raters who
        # disagree, or three different clarity scores) has no majority and is left out
        majority = {i: m for i, row in zip(items, table) if (m := _majority(row, labels)) is not None}
        out["criteria"][c] = {"n_rated_by_all": len(items), "fleiss_kappa": round(fleiss_kappa(table, labels), 3),
                              "cohen_kappa_pairs": pairs, "all_agree": round(exact, 3),
                              "mean_rating": round(sum(majority.values()) / len(majority), 3) if majority else None,
                              "no_majority": len(items) - len(majority)}
        if c == "correct":
            # how often the automatic exact-match scorer agrees with the human majority
            chat = [k for k in key if k["component"] == "chat" and k["item"] in majority]
            if chat:
                out["auto_scorer_vs_humans"] = {
                    "n": len(chat),
                    "agreement": round(sum(int(k["auto_correct"]) == majority[k["item"]] for k in chat) / len(chat), 3),
                    "cohen_kappa": round(cohen_kappa([int(k["auto_correct"]) for k in chat],
                                                     [majority[k["item"]] for k in chat], [0, 1]), 3)}
    for comp in ("chat", "reminder"):
        its = [k["item"] for k in key if k["component"] == comp]
        if its:
            means = {}
            for c, l in CRITERIA.items():
                ms = [m for i in its if (m := _majority([sheets[n].get(i, {}).get(c) for n in names], l)) is not None]
                means[c] = round(sum(ms) / len(ms), 3) if ms else None
            out[f"{comp}_majority_means"] = means
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--raters", nargs="+", required=True)
    s.add_argument("--chat", type=int, default=30)
    s.add_argument("--reminders")
    g = sub.add_parser("agree")
    g.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "sheet":
        make_sheets(a.raters, a.chat, a.reminders)
        return
    key = json.loads((SHEETS / "key.json").read_text(encoding="utf-8"))
    sheets = {p.stem.removeprefix("sheet_"): read_sheet(p) for p in sorted(SHEETS.glob("sheet_*.csv"))}
    # a sheet nobody has filled in yet would leave no item rated by everyone, so agreement
    # is computed over the raters who have rated; the rubric needs at least two
    blank = [n for n, s in sheets.items() if not any(s.values())]
    sheets = {n: s for n, s in sheets.items() if n not in blank}
    if blank:
        print(f"skipping unrated sheets: {', '.join(blank)}")
    if len(sheets) < 2:
        raise SystemExit(f"agreement needs at least two rated sheets; rated so far: {', '.join(sheets) or 'none'}")
    res = agreement(sheets, key)
    res["skipped_unrated"] = blank
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
