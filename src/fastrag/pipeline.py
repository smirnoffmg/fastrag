import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Protocol, TypeVar

from fastrag.domain import Answer, Citation, Passage, RefusalReason, SourceStatus
from fastrag.gate import has_evidence
from fastrag.generation.citations import check_citations
from fastrag.generation.llm import LLM
from fastrag.generation.prompt import NO_ANSWER, build_prompt
from fastrag.ports import ModelUnavailable, Source
from fastrag.sources.external import ExternalResult

Observer = Callable[[str, float], None]
log = logging.getLogger(__name__)
T = TypeVar("T")
Status = Mapping[str, SourceStatus]


class ExternalSearch(Protocol):
    @property
    def names(self) -> list[str]: ...

    async def search(self, query: str, k: int) -> ExternalResult: ...


def _refusal(reason: RefusalReason, external: Status, evidence: tuple[Passage, ...] = ()) -> Answer:
    return Answer("", (), True, reason, external, evidence)


class AnswerPipeline:
    def __init__(
        self,
        *,
        local: Source,
        external: ExternalSearch | None,
        llm: LLM,
        threshold: float,
        external_allowed: bool,
        context_k: int,
        context_chars: int,
        observe: Observer | None = None,
    ) -> None:
        self.local = local
        self.external = external
        self.llm = llm
        self.threshold = threshold
        self.external_allowed = external_allowed
        self.context_k = context_k
        self.context_chars = context_chars
        self.observe = observe

    @contextmanager
    def _stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.observe is not None:
                self.observe(name, time.perf_counter() - start)

    async def search(self, question: str) -> list[Passage]:
        return await self.local.search(question, self.context_k)

    async def _timed(self, name: str, work: Awaitable[T]) -> T:
        with self._stage(name):
            return await work

    async def _evidence(self, question: str) -> tuple[list[Passage], Status]:
        """Local and external sources are asked together on every question, and
        their fragments compete on the reranker's scale. Which fragments win is
        decided by score; the prompt tells the model to trust internal documents
        when the two disagree."""
        status: Status = {}
        external: list[Passage] = []
        local_search = self._timed("local_search", self.local.search(question, self.context_k))
        if self.external is None or not self.external_allowed:
            local = await local_search
        else:
            external_search = self._timed(
                "external_search", self.external.search(question, self.context_k)
            )
            local, result = await asyncio.gather(local_search, external_search)
            external, status = result.passages, result.status
        merged = sorted([*local, *external], key=lambda p: (-p.score, p.chunk_id))
        if not has_evidence(merged, self.threshold):
            return [], status
        return self._above_threshold(merged)[: self.context_k], status

    def _above_threshold(self, passages: Sequence[Passage]) -> list[Passage]:
        return [p for p in passages if p.score >= self.threshold]

    async def ask(self, question: str) -> Answer:
        external: Status = {}
        try:
            evidence, external = await self._evidence(question)
            return await self._answer(question, evidence, external)
        except ModelUnavailable as e:
            log.error("model unavailable: %s", e)
            return _refusal("model_unavailable", external)

    async def _answer(self, question: str, evidence: list[Passage], external: Status) -> Answer:
        if not evidence:
            return _refusal("insufficient_evidence", external)
        prompt = build_prompt(question, evidence, self.context_chars)
        by_id = {p.chunk_id: p for p in evidence}
        given = tuple(by_id[cid] for cid in prompt.labels.values())
        with self._stage("generation"):
            reply = (await self.llm.complete(prompt)).strip()
        if reply == NO_ANSWER or reply.startswith(NO_ANSWER):
            return _refusal("insufficient_evidence", external, given)
        valid, invalid = check_citations(reply, prompt.labels)
        # A label the model was not given is either invented or planted by a
        # fragment; either way the answer cannot be traced to its sources.
        if not valid or invalid:
            return _refusal("no_valid_citations", external, given)
        return Answer(reply, _citations(valid, evidence), False, None, external, given)


def _citations(chunk_ids: Sequence[str], evidence: Sequence[Passage]) -> tuple[Citation, ...]:
    by_id = {p.chunk_id: p for p in evidence}
    return tuple(
        Citation(cid, by_id[cid].doc_id, by_id[cid].title, by_id[cid].locator, by_id[cid].origin)
        for cid in chunk_ids
    )
