"""Retrieval benchmark for search_invoices (rubric D1 to D4, Table 5: Recall@K, MRR, nDCG).

IMPORTANT: this corpus is SYNTHETIC. It tests the retrievers and metrics and shows the
kind of gap to expect between lexical and semantic methods. For your report, rebuild the
corpus and queries from your REAL invoices (see README) and keep the same metrics code.

Relevance labels come from each invoice's structured attributes (customer, item category),
never from any retriever, so no system is graded against its own output.

Usage:
  python -m eval.retrieval_benchmark                      # keyword, bm25, tfidf_char
  python -m eval.retrieval_benchmark --dense BAAI/bge-small-en-v1.5   # adds dense + hybrid
"""
from __future__ import annotations

import argparse
import json
import math
import random
from datetime import date
from decimal import Decimal
from pathlib import Path

from app import ledger, retrieval
from app.schemas import ExtractedInvoice, LineItem, Party

# category -> (description variants used on invoices, phrases a user might type)
CATS = {
    # phrases: two word-overlapping ones, then one that shares NO word with any description of the
    # category (checked in tests). Whether a query is lexical/partial/semantic for its actual
    # relevant invoices is computed from the data in build_queries().
    "cement": (["Cement bag 50kg", "OPC cement sack", "Portland cement 50 kg"],
               ["cement", "portland bags", "concrete binder"]),
    "steel": (["Steel rod 12mm", "Rebar 12mm bundle", "Deformed steel bar"],
              ["steel rods", "rebar", "reinforcing iron"]),
    "tiles": (["Floor tile box", "Ceramic tiles 60x60", "Porcelain flooring tile"],
              ["floor tiles", "ceramic", "bathroom surfaces"]),
    "paint": (["Paint bucket 20L", "Emulsion paint 20 litre", "Wall paint white 20L"],
              ["paint", "emulsion", "decorating coating"]),
    "lighting": (["LED bulb 12W", "Energy saver lamp", "LED tube light"],
                 ["light bulbs", "lamps", "illumination fixtures"]),
    "rice": (["Rice sack 25kg", "Basmati rice 25 kg", "Long grain rice bag"],
             ["rice", "basmati", "staple cereal"]),
    "oil": (["Cooking oil carton", "Sunflower oil 5L x4", "Vegetable ghee tin"],
            ["cooking oil", "sunflower oil", "kitchen fats"]),
    "wire": (["Copper wire roll", "Electrical cable 2.5mm", "Insulated wire 90m"],
             ["copper wire", "electrical cable", "metal conductors"]),
}
# customer -> surface forms a user might type (first is canonical)
CUSTOMERS = {
    "Ali Traders": ["Ali Traders", "Ali Trader", "ali traders"],
    "Bismillah Store": ["Bismillah Store", "Bismillah Stores", "bismillah"],
    "Khan Enterprises": ["Khan Enterprises", "Khan Enterprise", "khan"],
    "Noor Hardware": ["Noor Hardware", "Noor Hardwares", "noor"],
    "Zeeshan Foods": ["Zeeshan Foods", "Zeeshan Food", "zeeshan"],
    "City Mart": ["City Mart", "Citymart", "city mart"],
    "Pak Steel": ["Pak Steel", "Pak Steels", "pak steel"],
    "Green Valley Farms": ["Green Valley Farms", "Green Valley Farm", "green valley"],
    "Lahore Tiles": ["Lahore Tiles", "Lahore Tile", "lahore"],
    "Metro Electric": ["Metro Electric", "Metro Electrics", "metro"],
}
K_VALUES = (3, 5, 10)


def build_corpus(n_invoices: int = 150, seed: int = 3):
    rng = random.Random(seed)
    con = ledger.connect()
    truth = {}                                   # invoice_id -> (customer, {category: description})
    for i in range(n_invoices):
        cust = rng.choice(list(CUSTOMERS))
        cats = rng.sample(list(CATS), rng.choice([1, 1, 2]))
        lines = []
        for cat in cats:
            desc = rng.choice(CATS[cat][0])
            lines.append(LineItem(description=desc, qty=Decimal(1), unit_price=Decimal(100), amount=Decimal(100)))
        total = Decimal(100 * len(lines))
        inv = ExtractedInvoice(supplier=Party(name="My Shop"), customer=Party(name=cust),
                               invoice_no=f"INV-{i + 1:04d}", issue_date=date(2026, 9, 1),
                               line_items=lines, subtotal=total, tax=Decimal(0), total=total)
        iid = ledger.add_invoice(con, inv)
        truth[iid] = (cust, {cat: ln.description for cat, ln in zip(cats, lines)})
    return con, truth


def query_type(item_phrase: str, relevant_descriptions: list[str]) -> str:
    """Computed from the data, not declared:
    lexical  = the phrase shares a word with EVERY relevant invoice's item description
    partial  = shares a word with some of them
    semantic = shares a word with none (only meaning can match it)."""
    q = set(retrieval.tokenize(item_phrase))
    hits = [bool(q & set(retrieval.tokenize(d))) for d in relevant_descriptions]
    return "lexical" if all(hits) else ("semantic" if not any(hits) else "partial")


def build_queries(truth: dict, n: int = 64, seed: int = 5):
    """One query per sampled (customer, category) pair with 1..5 relevant invoices."""
    rng = random.Random(seed)
    pairs: dict = {}
    for iid, (cust, cat_descs) in truth.items():
        for cat in cat_descs:
            pairs.setdefault((cust, cat), set()).add(iid)
    eligible = sorted(k for k, v in pairs.items() if 1 <= len(v) <= 5)
    rng.shuffle(eligible)
    queries = []
    for cust, cat in eligible[:n]:
        item_phrase = rng.choice(CATS[cat][1])
        cust_phrase = rng.choice(CUSTOMERS[cust])
        q = rng.choice([f"{item_phrase} for {cust_phrase}", f"{cust_phrase} {item_phrase}",
                        f"invoice with {item_phrase} from {cust_phrase}"])
        rel = sorted(pairs[(cust, cat)])
        qtype = query_type(item_phrase, [truth[i][1][cat] for i in rel])
        queries.append({"q": q, "relevant": rel, "type": qtype, "customer": cust, "category": cat})
    return queries


def recall_at_k(ranked, rel, k):
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def reciprocal_rank(ranked, rel):
    for i, d in enumerate(ranked, 1):
        if d in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def score(rankings, queries):
    def agg(idx):
        n = len(idx)
        if not n:
            return None
        rr = [reciprocal_rank(rankings[i], set(queries[i]["relevant"])) for i in idx]
        out = {"n": n, "MRR": sum(rr) / n,
               "nDCG@10": sum(ndcg_at_k(rankings[i], set(queries[i]["relevant"])) for i in idx) / n}
        for k in K_VALUES:
            out[f"Recall@{k}"] = sum(recall_at_k(rankings[i], queries[i]["relevant"], k) for i in idx) / n
        out["Hit@1"] = sum(1 for i in idx if rankings[i][:1] and rankings[i][0] in queries[i]["relevant"]) / n
        return out, rr
    allidx = list(range(len(queries)))
    res, rr_all = agg(allidx)
    res["by_type"] = {t: agg([i for i in allidx if queries[i]["type"] == t])[0]
                      for t in ("lexical", "partial", "semantic") if any(q["type"] == t for q in queries)}
    # bootstrap 95% CI on MRR (seeded)
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(rr_all) for _ in rr_all) / len(rr_all) for _ in range(1000))
    res["MRR_CI95"] = [boots[25], boots[974]]
    return res


def failures(name, rankings, queries, limit=12):
    out = []
    for r, q in zip(rankings, queries):
        if reciprocal_rank(r, set(q["relevant"])) < 1.0:
            top = r[0] if r else None
            wrong_customer = top is not None and top not in q["relevant"]
            out.append({"system": name, "query": q["q"], "type": q["type"], "relevant": q["relevant"],
                        "top3": r[:3], "cause": "item_not_matched" if q["type"] == "semantic" else
                        ("customer_or_ranking_error" if wrong_customer else "relevant_not_first")})
    return out[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", help="sentence-transformers model name, e.g. BAAI/bge-small-en-v1.5")
    ap.add_argument("--out", default="results/retrieval.json")
    a = ap.parse_args()

    con, truth = build_corpus()
    queries = build_queries(truth)
    docs = retrieval.corpus_from_ledger(con)
    assert len(queries) >= 50, "rubric D1 needs at least 50 test queries"

    systems = {
        "keyword (baseline)": lambda q: [r["invoice_id"] for r in ledger.search_invoices_keyword(con, q, 10)],
        "bm25": retrieval.BM25Retriever(docs).rank,
        "tfidf_char": retrieval.CharTfidfRetriever(docs).rank,
    }
    if a.dense:
        try:
            embed, prefix = retrieval.sentence_transformers_embedder(a.dense)
            dense = retrieval.DenseRetriever(docs, embed, prefix)
            systems["dense"] = dense.rank
            systems["hybrid (bm25+dense)"] = retrieval.HybridRetriever(
                [retrieval.BM25Retriever(docs), dense]).rank
        except Exception as e:
            print(f"dense skipped: {e}")
    else:
        print("dense/hybrid NOT run (pass --dense MODEL on a machine that can download it)")

    report, fails = {}, []
    for name, fn in systems.items():
        rankings = [fn(q["q"]) if name.startswith("keyword") else fn(q["q"], 10) for q in queries]
        report[name] = score(rankings, queries)
        fails += failures(name, rankings, queries)

    counts = {t: sum(q["type"] == t for q in queries) for t in ("lexical", "partial", "semantic")}
    print(f"\n{len(docs)} invoices, {len(queries)} queries {counts}")
    print(f"{'system':22} {'MRR':>6} {'R@3':>6} {'R@5':>6} {'R@10':>6} {'nDCG':>6} | MRR lexical / partial / semantic")
    for name, r in report.items():
        bt = r["by_type"]
        cells = " / ".join(f"{bt[t]['MRR']:.3f}" if t in bt else "  -  " for t in ("lexical", "partial", "semantic"))
        print(f"{name:22} {r['MRR']:6.3f} {r['Recall@3']:6.3f} {r['Recall@5']:6.3f} {r['Recall@10']:6.3f} "
              f"{r['nDCG@10']:6.3f} | {cells}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"synthetic": True, "n_docs": len(docs), "n_queries": len(queries),
                                       "queries": queries, "results": report, "failure_examples": fails}, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
