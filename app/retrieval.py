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


def _default_factory():
    # KHATA_RETRIEVER=dense switches the chat tool to embeddings (best on our benchmark);
    # BM25 stays the default so the app runs without downloading a model.
    import os
    return dense_factory if os.getenv("KHATA_RETRIEVER", "bm25").lower() == "dense" else BM25Retriever


def search(con, query: str, limit: int = 5, retriever_factory=None) -> list[dict]:
    """Used by the chat tool."""
    docs = corpus_from_ledger(con)
    if not docs:
        return []
    ids = (retriever_factory or _default_factory())(docs).rank(query, limit)
    rows = {r["id"]: r for r in con.execute(
        "SELECT id, invoice_no, issue_date FROM invoices WHERE id IN (%s)" % ",".join("?" * len(ids)), ids)} if ids else {}
    return [{"invoice_id": i, "invoice_no": rows[i]["invoice_no"], "issue_date": rows[i]["issue_date"]}
            for i in ids if i in rows]
