"""Retrieval for the `search_invoices` tool and the retrieval benchmark.

Retrievers take a corpus of (invoice_id, text) pairs and return ranked invoice ids.
Numbers are never answered from retrieval: it only finds WHICH invoice/customer a
vague question refers to; balances still come from SQL.

Systems (compared in eval/retrieval_benchmark.py):
  keyword     substring match baseline (ledger.search_invoices_keyword)
  bm25        lexical ranking with light plural stemming
  tfidf_char  char 3-gram TF-IDF cosine (robust to typos and word forms)
  dense       sentence embeddings + cosine (embedder is pluggable, e.g. BGE/E5/OpenAI)
  hybrid      reciprocal-rank fusion of bm25 + dense
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Protocol, Sequence

import numpy as np

Doc = tuple[int, str]
_TOK = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOK.findall(text.lower()):
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                      # crude plural stemming: "rods" -> "rod"
        out.append(t)
    return out


class Retriever(Protocol):
    def rank(self, query: str, k: int = 10) -> list[int]: ...


class BM25Retriever:
    def __init__(self, docs: Sequence[Doc], k1: float = 1.5, b: float = 0.75):
        self.ids = [d[0] for d in docs]
        self.tf = [Counter(tokenize(d[1])) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for c, ln in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = c.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / (self.avg or 1)))
            out.append(s)
        return out

    def rank(self, query: str, k: int = 10) -> list[int]:
        return _top(self.ids, self.scores(query), k)


def _top(ids: list[int], scores: Sequence[float], k: int) -> list[int]:
    # stable: ties keep corpus order, so results are deterministic
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    return [ids[i] for i in order[:k] if scores[i] > 0]


def _char_grams(text: str, n: int = 3) -> Counter:
    c: Counter = Counter()
    for tok in tokenize(text):
        p = f" {tok} "
        for i in range(max(1, len(p) - n + 1)):
            c[p[i:i + n]] += 1
    return c


class CharTfidfRetriever:
    def __init__(self, docs: Sequence[Doc]):
        self.ids = [d[0] for d in docs]
        grams = [_char_grams(d[1]) for d in docs]
        df: Counter = Counter()
        for g in grams:
            df.update(g.keys())
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + v)) + 1 for t, v in df.items()}
        self.vecs = [self._vec(g) for g in grams]

    def _vec(self, g: Counter) -> dict:
        v = {t: (1 + math.log(f)) * self.idf.get(t, 0.0) for t, f in g.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def rank(self, query: str, k: int = 10) -> list[int]:
        q = self._vec(_char_grams(query))
        scores = [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.vecs]
        return _top(self.ids, scores, k)


Embedder = Callable[[list[str]], "np.ndarray"]


class DenseRetriever:
    """embed(list[str]) -> (n, d) array. Vectors are L2-normalised here."""

    def __init__(self, docs: Sequence[Doc], embed: Embedder, query_prefix: str = ""):
        self.ids = [d[0] for d in docs]
        self.embed, self.prefix = embed, query_prefix
        self.mat = self._norm(np.asarray(embed([d[1] for d in docs]), dtype=float))

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return m / n

    def rank(self, query: str, k: int = 10) -> list[int]:
        q = self._norm(np.asarray(self.embed([self.prefix + query]), dtype=float))[0]
        sims = self.mat @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [self.ids[i] for i in order]


def sentence_transformers_embedder(model: str = "BAAI/bge-small-en-v1.5") -> tuple[Embedder, str]:
    """Local open-source embedder. Needs `pip install sentence-transformers` and model download.
    Returns (embed_fn, query_prefix); BGE retrieval models expect this query instruction."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model)
    prefix = "Represent this sentence for searching relevant passages: " if "bge" in model.lower() else ""
    return (lambda texts: m.encode(texts, normalize_embeddings=True)), prefix


def rrf(rankings: list[list[int]], k: int = 60, top: int = 10) -> list[int]:
    """Reciprocal rank fusion."""
    score: dict[int, float] = {}
    for r in rankings:
        for pos, doc in enumerate(r):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + pos + 1)
    return [d for d, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:top]]


class HybridRetriever:
    def __init__(self, parts: Sequence[Retriever], pool: int = 30):
        self.parts, self.pool = parts, pool

    def rank(self, query: str, k: int = 10) -> list[int]:
        return rrf([p.rank(query, self.pool) for p in self.parts], top=k)


def corpus_from_ledger(con) -> list[Doc]:
    return [(r["id"], r["search_text"]) for r in con.execute("SELECT id, search_text FROM invoices ORDER BY id")]


# One document per line item ("Ali Traders: Steel rod 12mm"), so an invoice with several
# items is not diluted into one averaged vector (cause C in the A3 retrieval analysis).
def item_corpus_from_ledger(con) -> list[Doc]:
    return [(r[0], f"{r[1]}: {r[2]}") for r in con.execute(
        "SELECT i.id, c.canonical_name, l.description FROM line_items l JOIN invoices i ON i.id = l.invoice_id "
        "JOIN customers c ON c.id = i.customer_id ORDER BY i.id, l.rowid")]


def customer_names(con) -> dict[int, list[str]]:
    out = {}
    for r in con.execute("SELECT id, canonical_name, aliases FROM customers"):
        out[r[0]] = [r[1]] + [a for a in (r[2] or "").split("|") if a]
    return out


def invoice_customers(con) -> dict[int, int]:
    return {r[0]: r[1] for r in con.execute("SELECT id, customer_id FROM invoices")}


# Ranks an item-level retriever's hits back to invoices, keeping each invoice's best rank.
class MaxPoolRetriever:
    def __init__(self, item_retriever, pool: int = 60):
        self.inner, self.pool = item_retriever, pool

    def rank(self, query: str, k: int = 10) -> list[int]:
        out: list[int] = []
        for iid in self.inner.rank(query, self.pool):
            if iid not in out:
                out.append(iid)
        return out[:k]


# Finds which customer a query names, tolerating plurals and typos: each customer name is
# compared with every same-length window of query words. Returns None when no name is close.
def detect_customer(query: str, names: dict[int, list[str]], threshold: float = 0.8) -> int | None:
    import difflib
    words = query.lower().split()
    best, best_id = 0.0, None
    for cid, forms in names.items():
        for form in forms:
            n = len(form.split())
            for i in range(max(1, len(words) - n + 1)):
                score = difflib.SequenceMatcher(None, " ".join(words[i:i + n]), form.lower()).ratio()
                if score > best:
                    best, best_id = score, cid
    return best_id if best >= threshold else None


# Cause A in the A3 retrieval analysis was the right item for the wrong customer. When a
# query names a customer, that customer's invoices are ranked first, in the base order.
class CustomerFilter:
    def __init__(self, base, names: dict[int, list[str]], doc_customer: dict[int, int], pool: int = 100):
        self.base, self.names, self.doc_customer, self.pool = base, names, doc_customer, pool

    def rank(self, query: str, k: int = 10) -> list[int]:
        ranked = self.base.rank(query, self.pool)
        cid = detect_customer(query, self.names)
        if cid is None:
            return ranked[:k]
        mine = [d for d in ranked if self.doc_customer.get(d) == cid]
        return (mine + [d for d in ranked if self.doc_customer.get(d) != cid])[:k]


# Cause B was a query word too far from any invoice wording. A small lexicon of the
# Roman Urdu and trade words an owner uses for the shop's item catalogue is appended to
# the query before ranking. It deliberately leaves out the English paraphrases used as
# "semantic" benchmark queries (binder, cereal, conductors, ...), which only meaning can
# match. The Roman Urdu words are the common names for these items and are also the ones
# the benchmark's Roman Urdu queries use, so gains on those queries are optimistic.
SYNONYMS = {
    "sariya": "steel rod rebar", "chawal": "rice", "rang": "paint", "tel": "oil", "taar": "wire cable",
    "bijli": "electrical", "bori": "bag sack", "dabba": "box",
    "rebar": "steel rod", "ghee": "oil", "bulb": "led lamp", "cable": "wire",
}


class SynonymExpander:
    def __init__(self, base, synonyms: dict[str, str] | None = None):
        self.base, self.synonyms = base, synonyms or SYNONYMS

    def expand(self, query: str) -> str:
        extra = [self.synonyms[w] for w in re.findall(r"[a-z]+", query.lower()) if w in self.synonyms]
        return " ".join([query] + extra)

    def rank(self, query: str, k: int = 10) -> list[int]:
        return self.base.rank(self.expand(query), k)


_EMBEDDERS: dict = {}


# Dense retriever for the live product. The embedding model is loaded once per process
# and reused, since loading it takes a few seconds on a CPU.
def dense_factory(docs: Sequence[Doc]) -> DenseRetriever:
    import os
    name = os.getenv("KHATA_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    if name not in _EMBEDDERS:
        _EMBEDDERS[name] = sentence_transformers_embedder(name)
    embed, prefix = _EMBEDDERS[name]
    return DenseRetriever(docs, embed, prefix)


_DENSE_CACHE: dict = {}


# The system chosen on the A4 retrieval benchmark (eval/retrieval_benchmark_v2.py, dev
# MRR 0.900, held-out test MRR 0.930 against 0.666 for BM25): dense BGE over line items,
# a Roman Urdu and trade-word lexicon, and a customer filter. KHATA_RETRIEVER=bm25 keeps
# the lexicon and filter but skips the embedding model (tests and CI use this), and the
# same fallback is used if the model cannot be loaded.
def product_retriever(con):
    import os
    base = None
    if os.getenv("KHATA_RETRIEVER", "dense").lower() == "dense":
        try:
            item_docs = item_corpus_from_ledger(con)
            name = os.getenv("KHATA_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
            key = (name, tuple(item_docs))
            if key not in _DENSE_CACHE:
                if name not in _EMBEDDERS:
                    _EMBEDDERS[name] = sentence_transformers_embedder(name)
                embed, prefix = _EMBEDDERS[name]
                # one ledger is cached at a time; it is re-embedded when invoices change
                _DENSE_CACHE.clear()
                _DENSE_CACHE[key] = MaxPoolRetriever(DenseRetriever(item_docs, embed, prefix))
            base = _DENSE_CACHE[key]
        except Exception:
            base = None
    if base is None:
        base = BM25Retriever(corpus_from_ledger(con))
    return CustomerFilter(SynonymExpander(base), customer_names(con), invoice_customers(con))


def search(con, query: str, limit: int = 5, retriever_factory=None) -> list[dict]:
    """Used by the chat tool."""
    docs = corpus_from_ledger(con)
    if not docs:
        return []
    retriever = retriever_factory(docs) if retriever_factory else product_retriever(con)
    ids = retriever.rank(query, limit)
    rows = {r["id"]: r for r in con.execute(
        "SELECT i.id, i.invoice_no, i.issue_date, c.canonical_name FROM invoices i JOIN customers c "
        "ON c.id = i.customer_id WHERE i.id IN (%s)" % ",".join("?" * len(ids)), ids)} if ids else {}
    return [{"invoice_id": i, "invoice_no": rows[i]["invoice_no"], "issue_date": rows[i]["issue_date"],
             "customer": rows[i]["canonical_name"]} for i in ids if i in rows]
