import pytest

from rageval.chunking import Chunk
from rageval.index import TfidfIndex
from rageval.metrics import (
    correctness,
    coverage,
    faithfulness,
    first_relevant_rank,
    mrr,
    recall_at_k,
)


def test_recall_and_mrr_known_values():
    ranks = [1, 2, None, 4]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.5
    assert recall_at_k(ranks, 5) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert recall_at_k([], 3) == 0.0 and mrr([]) == 0.0


def test_relevance_by_coverage_of_evidence():
    evidence = "O galpão abre das 6h às 19h."
    assert coverage(evidence, "galpão abre 6h 19h") == 1.0
    texts = ["nada a ver", "o galpão abre cedo", "o galpão abre às 6h e fecha às 19h"]
    assert first_relevant_rank(texts, evidence, 0.5) == 2  # 2 de 4 termos
    assert first_relevant_rank(texts, evidence, 1.0) == 3
    assert first_relevant_rank(texts[:1], evidence, 0.6) is None


def test_faithfulness_counts_supported_sentences():
    ctx = "A feira acontece no último domingo do mês. Não é permitido vender."
    assert faithfulness("A feira acontece no último domingo.", ctx) == 1.0
    half = faithfulness("A feira acontece no último domingo. Cobram ingresso de visitantes.", ctx)
    assert half == 0.5
    assert faithfulness("", ctx) == 1.0


def test_correctness_accepts_alternatives_and_ignores_accents():
    assert correctness("Até 30 dias úteis.", ["30 dias"]) == 1.0
    assert correctness("Pode, sim.", ["nao|não pode"]) == 0.0
    assert correctness("Não pode.", ["sim|nao pode"]) == 1.0
    assert correctness("qualquer", []) == 1.0


def test_tfidf_ranks_matching_chunk_first_and_is_stable():
    chunks = [
        Chunk("a#0", "a", "regas com mangueira de manhã"),
        Chunk("b#0", "b", "ferramentas do galpão"),
        Chunk("c#0", "c", "ferramentas do galpão"),
    ]
    idx = TfidfIndex(chunks)
    assert idx.search("horário da mangueira", 1)[0].chunk.chunk_id == "a#0"
    tied = idx.search("galpão", 2)
    assert [h.chunk.chunk_id for h in tied] == ["b#0", "c#0"]
    with pytest.raises(ValueError):
        TfidfIndex([])
