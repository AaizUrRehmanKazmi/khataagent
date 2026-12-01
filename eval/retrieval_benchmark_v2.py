# Retrieval benchmark v2 for A4 (rubric D1-D4): 165 labelled queries over a 300 invoice
# corpus, split into dev and held-out test BY (customer, item) PAIR, so no set of
# relevant invoices appears in both splits.
#
# Adds hard cases to the A3 benchmark (eval/retrieval_benchmark.py, kept unchanged):
# misspelled items and customers, Roman Urdu, and two-item queries. Relevance labels
# come from each invoice's structured attributes (customer, item category), never from
# a retriever.
#
#   python -m eval.retrieval_benchmark_v2 --split dev            # choose a system on dev
#   python -m eval.retrieval_benchmark_v2 --split test --out results/retrieval_v2_test.json
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from app import retrieval
from eval import retrieval_benchmark as v1

CATS = v1.CATS
CUSTOMERS = v1.CUSTOMERS
# how an owner might name each category in Roman Urdu
ROMAN_URDU = {"cement": "cement ki bori", "steel": "sariya", "tiles": "tiles ka dabba", "paint": "rang",
              "lighting": "bulb", "rice": "chawal", "oil": "khane ka tel", "wire": "bijli ki taar"}
QUOTAS = {"standard": 80, "typo_item": 20, "typo_customer": 20, "roman_urdu": 25, "multi_item": 20}


def build_corpus():
    return v1.build_corpus(n_invoices=300, seed=13)


def _typo(rng, text):
    words = text.split()
    i = max(range(len(words)), key=lambda j: len(words[j]))
    w = words[i]
    if len(w) < 4:
        return text
    p = rng.randrange(1, len(w) - 1)
    words[i] = rng.choice([w[:p] + w[p + 1:], w[:p] + w[p + 1] + w[p] + w[p + 2:]])
    return " ".join(words)


def build_queries(truth: dict, seed: int = 29) -> list[dict]:
    rng = random.Random(seed)
    pairs: dict = {}
    for iid, (cust, cat_descs) in truth.items():
        for cat in cat_descs:
            pairs.setdefault((cust, cat), set()).add(iid)
    eligible = sorted(k for k, v in pairs.items() if 1 <= len(v) <= 8)
    rng.shuffle(eligible)
    # a third of the pairs are dev, the rest test; every query inherits its pair's split
    n_dev = len(eligible) // 3
    split_of = {p: ("dev" if i < n_dev else "test") for i, p in enumerate(eligible)}
    by_cust: dict = {}
    for cust, cat in eligible:
        by_cust.setdefault(cust, []).append(cat)

    def one(kind):
        cust, cat = rng.choice(eligible)
        rel = set(pairs[(cust, cat)])
        item, cust_form = rng.choice(CATS[cat][1]), rng.choice(CUSTOMERS[cust])
        cats = [cat]
        if kind == "typo_item":
            item = _typo(rng, item)
        elif kind == "typo_customer":
            cust_form = _typo(rng, CUSTOMERS[cust][0])
        elif kind == "roman_urdu":
            return {"q": rng.choice(["{c} ka {i} wala bill", "{i} ki invoice {c} ki", "{c} ko {i} kab becha tha"]).format(
                c=cust_form, i=ROMAN_URDU[cat]), "relevant": sorted(rel), "customer": cust, "categories": cats,
                "split": split_of[(cust, cat)]}
        elif kind == "multi_item":
            others = [c for c in by_cust[cust] if c != cat and split_of[(cust, c)] == split_of[(cust, cat)]]
            if not others:
                return None
            cat2 = rng.choice(others)
            rel |= pairs[(cust, cat2)]
            cats = [cat, cat2]
            item = f"{item} and {rng.choice(CATS[cat2][1])}"
        q = rng.choice([f"{item} for {cust_form}", f"{cust_form} {item}", f"invoice with {item} from {cust_form}"])
        return {"q": q, "relevant": sorted(rel), "customer": cust, "categories": cats, "split": split_of[(cust, cat)]}

    queries, seen = [], set()
    for kind, n in QUOTAS.items():
        got = 0
        while got < n:
            q = one(kind)
            if q is None or q["q"] in seen:
                continue
            seen.add(q["q"])
            q["type"] = kind
            if kind == "standard":
                q["subtype"] = v1.query_type(q["q"], [truth[i][1][q["categories"][0]] for i in q["relevant"]])
            queries.append(q)
            got += 1
    for i, q in enumerate(queries):
        q["id"] = f"r{i + 1:03d}"
    return queries


def systems(con, truth, dense_models=("BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2")):
    docs = retrieval.corpus_from_ledger(con)
    item_docs = retrieval.item_corpus_from_ledger(con)
    names = retrieval.customer_names(con)
    doc_customer = retrieval.invoice_customers(con)
    out = {"keyword (baseline)": lambda q, k=10: [r["invoice_id"] for r in v1.ledger.search_invoices_keyword(con, q, k)],
           "bm25": retrieval.BM25Retriever(docs).rank,
           "tfidf_char": retrieval.CharTfidfRetriever(docs).rank}
    for model in dense_models:
        tag = "bge" if "bge" in model else "e5"
        embed, prefix = retrieval.sentence_transformers_embedder(model)
        dense = retrieval.DenseRetriever(docs, embed, prefix)
        out[f"dense_{tag}"] = dense.rank
        out[f"hybrid_{tag} (bm25+dense)"] = retrieval.HybridRetriever([retrieval.BM25Retriever(docs), dense]).rank
        if tag == "bge":
            per_item = retrieval.MaxPoolRetriever(retrieval.DenseRetriever(item_docs, embed, prefix))
            filtered = lambda base: retrieval.CustomerFilter(base, names, doc_customer)
            out["dense_bge + customer filter"] = filtered(dense).rank
            out["dense_bge per item + customer filter"] = filtered(per_item).rank
            out["hybrid_bge + customer filter"] = filtered(retrieval.HybridRetriever(
                [retrieval.BM25Retriever(docs), dense])).rank
            syn = retrieval.SynonymExpander(retrieval.HybridRetriever([retrieval.BM25Retriever(docs), dense]))
            out["hybrid_bge + synonyms + customer filter"] = filtered(syn).rank
            out["dense_bge per item + synonyms + customer filter"] = filtered(retrieval.SynonymExpander(per_item)).rank
            out["hybrid_bge per item + synonyms + customer filter"] = filtered(retrieval.SynonymExpander(
                retrieval.HybridRetriever([retrieval.BM25Retriever(docs), per_item]))).rank
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--out")
    a = ap.parse_args()
    con, truth = build_corpus()
    allq = build_queries(truth)
    queries = [q for q in allq if q["split"] == a.split]
    report, fails = {}, []
    for name, fn in systems(con, truth).items():
        rankings = [fn(q["q"], 10) for q in queries]
        res = v1.score(rankings, [{**q, "type": q["type"]} for q in queries])
        # by_type in v1.score only knows lexical/partial/semantic, so recompute for v2 types
        res["by_type"] = {t: v1.score([rankings[i] for i, q in enumerate(queries) if q["type"] == t],
                                      [q for q in queries if q["type"] == t])
                          for t in QUOTAS if any(q["type"] == t for q in queries)}
        for t in res["by_type"].values():
            t.pop("by_type", None)
        report[name] = res
        fails += [{"system": name, "id": q["id"], "query": q["q"], "type": q["type"], "relevant": q["relevant"],
                   "top3": r[:3]} for r, q in zip(rankings, queries) if v1.reciprocal_rank(r, set(q["relevant"])) < 1.0]
    print(f"\n{a.split}: {len(queries)} queries of {len(allq)}; "
          + ", ".join(f"{t} {sum(q['type'] == t for q in queries)}" for t in QUOTAS))
    print(f"{'system':48} {'MRR':>6} {'R@5':>6} {'nDCG':>6} | MRR " + " / ".join(QUOTAS))
    for name, r in report.items():
        cells = " / ".join(f"{r['by_type'][t]['MRR']:.2f}" if t in r["by_type"] else " - " for t in QUOTAS)
        print(f"{name:48} {r['MRR']:6.3f} {r['Recall@5']:6.3f} {r['nDCG@10']:6.3f} | {cells}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"synthetic": True, "split": a.split, "n_docs": len(truth),
                                           "n_queries": len(queries), "queries": queries, "results": report,
                                           "failures": fails}, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
