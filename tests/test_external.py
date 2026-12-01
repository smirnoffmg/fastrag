import asyncio
from collections.abc import Sequence

import pytest

from fastrag.domain import Passage
from fastrag.sources.base import SourceUnavailable
from fastrag.sources.external import ExternalSources


def ext(cid: str, text: str) -> Passage:
    return Passage(cid, cid, cid, "url", text, "external", 0.0)


class Fixed:
    def __init__(self, *passages: Passage) -> None:
        self.passages = list(passages)

    async def search(self, query: str, k: int) -> list[Passage]:
        return self.passages[:k]


class Down:
    async def search(self, query: str, k: int) -> list[Passage]:
        raise SourceUnavailable("HTTP 503")


class Slow:
    async def search(self, query: str, k: int) -> list[Passage]:
        await asyncio.sleep(5)
        return [ext("slow:1", "never")]


class LengthReranker:
    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(t)) for t in texts]


def sources(**named: object) -> ExternalSources:
    return ExternalSources(named, LengthReranker(), deadline_s=0.2, rerank_chars=1500)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_all_sources_are_reranked_onto_one_scale() -> None:
    result = await sources(
        wikipedia=Fixed(ext("wikipedia:1", "a")), ruwiki=Fixed(ext("ruwiki:1", "a" * 10))
    ).search("q", k=5)
    assert [p.chunk_id for p in result.passages] == ["ruwiki:1", "wikipedia:1"]
    assert [p.score for p in result.passages] == [
        float(len("ruwiki:1\n" + "a" * 10)),
        float(len("wikipedia:1\na")),
    ]
    assert result.status == {"wikipedia": "ok", "ruwiki": "ok"}


@pytest.mark.anyio
async def test_one_source_down_does_not_take_the_others_with_it() -> None:
    result = await sources(wikipedia=Fixed(ext("wikipedia:1", "x")), ruwiki=Down()).search("q", 5)
    assert [p.chunk_id for p in result.passages] == ["wikipedia:1"]
    assert result.status == {"wikipedia": "ok", "ruwiki": "unavailable"}


@pytest.mark.anyio
async def test_source_past_the_deadline_counts_as_unavailable() -> None:
    result = await sources(wikipedia=Fixed(ext("wikipedia:1", "x")), slow=Slow()).search("q", 5)
    assert result.status == {"wikipedia": "ok", "slow": "unavailable"}
    assert [p.chunk_id for p in result.passages] == ["wikipedia:1"]


@pytest.mark.anyio
async def test_all_down_gives_no_passages_and_does_not_call_the_reranker() -> None:
    class Exploding:
        async def score(self, query: str, texts: Sequence[str]) -> list[float]:
            raise AssertionError("reranker called with nothing to rank")

    s = ExternalSources({"a": Down(), "b": Down()}, Exploding(), deadline_s=0.2, rerank_chars=1500)
    result = await s.search("q", 5)
    assert result.passages == []
    assert result.status == {"a": "unavailable", "b": "unavailable"}


@pytest.mark.anyio
async def test_missed_deadline_is_recorded_by_the_source_breaker() -> None:
    from fastrag.sources.breaker import CircuitBreaker

    breaker = CircuitBreaker(failure_threshold=1, reset_after=30.0)
    s = ExternalSources(
        {"slow": Slow()},
        LengthReranker(),
        deadline_s=0.05,
        rerank_chars=1500,
        breakers={"slow": breaker},
    )
    await s.search("q", 5)
    assert breaker.snapshot() == {"state": "open", "timeouts": 1, "errors": 0}
