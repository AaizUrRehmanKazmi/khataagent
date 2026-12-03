import math
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from app import ledger, retrieval, tools
from app.schemas import ExtractedInvoice, LineItem, Party
from eval import retrieval_benchmark as rb

DOCS = [(1, "Ali Traders Cement bag 50kg"), (2, "Ali Traders Rice sack 25kg"),
        (3, "Khan Enterprises Ceramic tiles 60x60"), (4, "Khan Enterprises Steel rod 12mm")]


def test_tokenize_light_stemming():
    assert retrieval.tokenize("Steel RODS, tiles; glass") == ["steel", "rod", "tile", "glass"]


def test_bm25_ranks_exact_term_first_and_returns_nothing_for_no_match():
    r = retrieval.BM25Retriever(DOCS)
    assert r.rank("steel rods", 3)[0] == 4
    assert r.rank("zzzz qqqq", 3) == []


def test_char_tfidf_survives_typo_where_bm25_finds_nothing():
    docs = [(1, "ceramic floor"), (2, "rice sack")]
    assert retrieval.BM25Retriever(docs).rank("ceramc", 2) == []
    assert retrieval.CharTfidfRetriever(docs).rank("ceramc", 2)[0] == 1


def test_rrf_fusion_orders_by_agreement_and_dedups():
    assert retrieval.rrf([[1, 2, 3], [3, 1, 4]], top=4)[:2] == [1, 3]
    assert len(set(retrieval.rrf([[1, 2], [2, 1]], top=5))) == 2


CONCEPTS = {"cement": 0, "concrete": 0, "binder": 0, "rice": 1, "cereal": 1, "staple": 1,
            "tile": 2, "ceramic": 2, "steel": 3, "rod": 3, "iron": 3}


def toy_embed(texts):
    """Stand-in for a real model: words of the same concept share a dimension."""
    out = np.zeros((len(texts), 4))
    for i, t in enumerate(texts):
        for tok in retrieval.tokenize(t):
            if tok in CONCEPTS:
                out[i, CONCEPTS[tok]] += 1
    return out


def test_dense_retriever_matches_meaning_without_shared_words_plumbing():
    d = retrieval.DenseRetriever(DOCS, toy_embed)
    assert d.rank("concrete binder", 1) == [1]          # no word in common with doc 1
    assert d.rank("staple cereal", 1) == [2]
    assert retrieval.BM25Retriever(DOCS).rank("concrete binder", 1) == []


def test_hybrid_combines_lexical_and_dense():
    bm = retrieval.BM25Retriever(DOCS)
    h = retrieval.HybridRetriever([bm, retrieval.DenseRetriever(DOCS, toy_embed)])
    assert h.rank("concrete binder", 1) == [1]
    assert h.rank("khan steel", 1) == [4]


def test_metrics_hand_computed():
    ranked, rel = [5, 1, 2], {1, 2}
    assert rb.recall_at_k(ranked, rel, 1) == 0
    assert rb.recall_at_k(ranked, rel, 3) == 1.0
    assert rb.reciprocal_rank(ranked, rel) == 0.5
    expect = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert rb.ndcg_at_k(ranked, rel, 3) == pytest.approx(expect)
    assert rb.reciprocal_rank([7, 8], {1}) == 0.0


def test_semantic_phrases_really_share_no_word_with_category_descriptions():
    for cat, (descs, phrases) in rb.CATS.items():
        desc_tokens = set(retrieval.tokenize(" ".join(descs)))
        assert not set(retrieval.tokenize(phrases[2])) & desc_tokens, cat


def test_benchmark_is_sound_and_deterministic():
    con, truth = rb.build_corpus()
    q1, q2 = rb.build_queries(truth), rb.build_queries(rb.build_corpus()[1])
    assert q1 == q2 and len(q1) >= 50
    for q in q1:
        assert q["relevant"], "every query needs at least one relevant invoice"
        # labels come from structured truth, recomputed independently here
        gold = sorted(i for i, (c, cats) in truth.items() if c == q["customer"] and q["category"] in cats)
        assert q["relevant"] == gold
        assert 1 <= len(gold) <= 5
    assert {q["type"] for q in q1} == {"lexical", "partial", "semantic"}


def test_query_type_is_computed_from_relevant_descriptions():
    assert rb.query_type("steel rods", ["Steel rod 12mm", "Deformed steel bar"]) == "lexical"
    assert rb.query_type("rebar", ["Steel rod 12mm", "Rebar 12mm bundle"]) == "partial"
    assert rb.query_type("reinforcing iron", ["Steel rod 12mm"]) == "semantic"


def test_score_reports_ci_and_breakdown():
    con, truth = rb.build_corpus()
    qs = rb.build_queries(truth)
    perfect = [q["relevant"] for q in qs]
    s = rb.score(perfect, qs)
    assert s["MRR"] == 1.0 and s["Recall@10"] == 1.0 and s["Hit@1"] == 1.0
    assert s["MRR_CI95"][0] <= s["MRR"] <= s["MRR_CI95"][1]
    none = rb.score([[] for _ in qs], qs)
    assert none["MRR"] == 0.0 and none["by_type"]["semantic"]["n"] > 0


def test_search_tool_uses_retrieval_and_returns_invoice_numbers():
    con = ledger.connect()
    for no, cust, desc in [("A-1", "Ali Traders", "Cement bag 50kg"), ("B-1", "Khan Enterprises", "Steel rod 12mm")]:
        ledger.add_invoice(con, ExtractedInvoice(
            supplier=Party(name="Shop"), customer=Party(name=cust), invoice_no=no, issue_date=date(2026, 9, 1),
            line_items=[LineItem(description=desc, qty=Decimal(1), unit_price=Decimal(10), amount=Decimal(10))],
            subtotal=Decimal(10), tax=Decimal(0), total=Decimal(10)))
    r = tools.dispatch(con, "search_invoices", {"query": "steel rod"})["results"]
    assert r and r[0]["invoice_no"] == "B-1"
    assert tools.dispatch(ledger.connect(), "search_invoices", {"query": "anything"})["results"] == []

# A4 retrieval fixes: customer filter, Roman Urdu lexicon and per-item ranking.
def _shop():
    from datetime import date
    from decimal import Decimal
    from app import ledger
    from app.schemas import ExtractedInvoice, LineItem, Party
    con = ledger.connect(":memory:")
    for no, cust, items in [("A-1", "Ali Traders", ["Steel rod 12mm"]), ("N-1", "Noor Hardware", ["Steel rod 12mm"]),
                            ("N-2", "Noor Hardware", ["Rice sack 25kg", "Paint bucket 20L"])]:
        lines = [LineItem(description=d, qty=Decimal(1), unit_price=Decimal(10), amount=Decimal(10)) for d in items]
        ledger.add_invoice(con, ExtractedInvoice(supplier=Party(name="Me"), customer=Party(name=cust), invoice_no=no,
                                                 issue_date=date(2026, 9, 1), line_items=lines,
                                                 subtotal=Decimal(10 * len(lines)), tax=Decimal(0),
                                                 total=Decimal(10 * len(lines))))
    return con


def test_customer_named_in_query_is_ranked_first():
    from app import retrieval
    con = _shop()
    assert retrieval.search(con, "steel rod for Noor Hardwares")[0]["invoice_no"] == "N-1"
    assert retrieval.search(con, "steel rod for ali trader")[0]["invoice_no"] == "A-1"


def test_roman_urdu_item_words_are_expanded():
    from app import retrieval
    con = _shop()
    assert retrieval.search(con, "Noor Hardware ka chawal wala bill")[0]["invoice_no"] == "N-2"
    assert "rice" in retrieval.SynonymExpander(None).expand("chawal")


def test_detect_customer_tolerates_typos_and_returns_none_for_strangers():
    from app import retrieval
    names = {1: ["Ali Traders"], 2: ["Noor Hardware"]}
    assert retrieval.detect_customer("rebar from Noor Hardwre", names) == 2
    assert retrieval.detect_customer("cement for Faisal Motors", names) is None


def test_max_pool_keeps_each_invoice_once():
    from app import retrieval

    class Items:
        def rank(self, q, k):
            return [5, 5, 3, 5, 7]
    assert retrieval.MaxPoolRetriever(Items()).rank("x", 10) == [5, 3, 7]
