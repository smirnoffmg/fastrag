from collections.abc import Sequence

import pytest

from fastrag.domain import Chunk
from fastrag.retrieval.fusion import rrf
from fastrag.retrieval.hybrid import HybridRetriever
from fastrag.retrieval.lexical import BM25

CHUNKS = [
    Chunk("vac#0", "vac", "Отпуск", "", "ежегодный отпуск составляет 28 календарных дней"),
    Chunk("sick#0", "sick", "Больничный", "", "больничный лист оформляют в первый день болезни"),
    Chunk("trip#0", "trip", "Командировка", "", "суточные в командировке 700 рублей"),
]


def test_bm25_ranks_the_chunk_with_query_terms_first() -> None:
    hits = BM25(CHUNKS).search("сколько дней отпуск", k=3)
    assert hits[0][0] == "vac#0"
    assert all(score > 0 for _, score in hits)


def test_bm25_returns_nothing_without_shared_terms() -> None:
    assert BM25(CHUNKS).search("ипотека", k=3) == []


def test_rrf_rewards_agreement_between_lists() -> None:
    assert rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)[0] == "b"


def test_rrf_breaks_ties_by_id_for_repeatability() -> None:
    assert rrf([["x"], ["y"]], k=60) == ["x", "y"]


class KeywordEmbedder:
    VOCAB = ("отпуск", "больничный", "командировка", "суточные")

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(w in t.lower()) for w in self.VOCAB] for t in texts]


class ReverseLengthReranker:
    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [1.0 / len(t) for t in texts]


@pytest.mark.anyio
async def test_hybrid_scores_passages_by_reranker_and_keeps_locators() -> None:
    embedder = KeywordEmbedder()
    vectors = await embedder.embed([c.title + " " + c.text for c in CHUNKS])
    retriever = HybridRetriever(
        CHUNKS,
        vectors,
        embedder,
        ReverseLengthReranker(),
        lexical_k=3,
        dense_k=3,
        rrf_k=60,
        rerank_candidates=3,
        rerank_chars=1500,
    )
    passages = await retriever.search("суточные командировка", k=2)
    assert passages[0].chunk_id == "trip#0"
    assert passages[0].origin == "local"
    assert passages[0].score >= passages[1].score


@pytest.mark.anyio
async def test_lexical_source_is_bm25_behind_the_source_port() -> None:
    from fastrag.retrieval.lexical import LexicalSource

    passages = await LexicalSource(CHUNKS).search("суточные командировка", k=2)
    assert passages[0].chunk_id == "trip#0"
    assert passages[0].origin == "local"
    assert passages[0].text == CHUNKS[2].text


def test_bm25_matches_russian_word_forms() -> None:
    hits = BM25(CHUNKS).search("отпуска в командировку", k=3)
    assert {cid for cid, _ in hits[:2]} == {"vac#0", "trip#0"}


def test_tokens_are_stemmed_by_script() -> None:
    from fastrag.retrieval.lexical import tokenize

    assert tokenize("Отпуском documents BM25") == ["отпуск", "document", "bm25"]


def test_bm25_over_chunks_without_words_finds_nothing() -> None:
    bm25 = BM25([Chunk("a#0", "a", "", "", "— … —")])
    assert bm25.search("отпуск", 5) == []
