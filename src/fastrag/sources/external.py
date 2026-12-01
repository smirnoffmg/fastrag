"""Several external sources behind one port.

Each source keeps its own breaker, timeout and cache, so one failing source
does not take the others down (bulkheads, Nygard, Release It!, p. 119).
Sources are queried in parallel under a common deadline. Their own scores are
not comparable (MediaWiki gives only a rank), so every passage goes through the
same cross-encoder as local passages, and the refusal threshold applies to them
on the same scale.
"""

import asyncio
import dataclasses
import logging
from collections.abc import Mapping
from dataclasses import dataclass

from fastrag.domain import Passage, SourceStatus
from fastrag.ports import Reranker, Source
from fastrag.sources.breaker import CircuitBreaker

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExternalResult:
    passages: list[Passage]
    status: Mapping[str, SourceStatus]


class ExternalSources:
    def __init__(
        self,
        sources: Mapping[str, Source],
        reranker: Reranker,
        *,
        deadline_s: float,
        rerank_chars: int,
        breakers: Mapping[str, CircuitBreaker] | None = None,
    ) -> None:
        self.sources = dict(sources)
        # A cancelled source cannot record its own timeout, so the deadline does it.
        self.breakers = dict(breakers or {})
        self.reranker = reranker
        self.deadline_s = deadline_s
        self.rerank_chars = rerank_chars

    @property
    def names(self) -> list[str]:
        return list(self.sources)

    async def search(self, query: str, k: int) -> ExternalResult:
        tasks = {
            name: asyncio.create_task(src.search(query, k)) for name, src in self.sources.items()
        }
        _, pending = await asyncio.wait(tasks.values(), timeout=self.deadline_s)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

        status: dict[str, SourceStatus] = {}
        passages: list[Passage] = []
        for name, task in tasks.items():
            if task.cancelled():
                log.warning("external source %s missed the %.1f s deadline", name, self.deadline_s)
                if name in self.breakers:
                    self.breakers[name].record_failure(timeout=True)
                status[name] = "unavailable"
            elif (error := task.exception()) is not None:
                log.warning("external source %s failed: %s", name, error)
                status[name] = "unavailable"
            else:
                status[name] = "ok"
                passages.extend(task.result())
        if not passages:
            return ExternalResult([], status)

        scores = await self.reranker.score(
            query, [(p.title + "\n" + p.text)[: self.rerank_chars] for p in passages]
        )
        ranked = sorted(
            (dataclasses.replace(p, score=s) for p, s in zip(passages, scores, strict=True)),
            key=lambda p: (-p.score, p.chunk_id),
        )
        return ExternalResult(ranked[:k], status)
