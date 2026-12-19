"""Composition root: the only place that knows which adapters stand behind the ports."""

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import aiohttp

from fastrag.adapters.local_models import load_reranker
from fastrag.adapters.models import ChatCompletionsLLM, OpenAIEmbedder
from fastrag.api.http import IndexSummary, Services
from fastrag.config import ExternalSourceSettings, Settings
from fastrag.generation.llm import LLM
from fastrag.indexing.build import Index, build_index, load_index_or_empty
from fastrag.pipeline import AnswerPipeline, Observer
from fastrag.ports import Embedder, Reranker, Source
from fastrag.retrieval.hybrid import HybridRetriever
from fastrag.retrieval.lexical import LexicalSource
from fastrag.sources.breaker import CircuitBreaker
from fastrag.sources.external import ExternalSources
from fastrag.sources.mediawiki import MediaWikiSource

log = logging.getLogger(__name__)

SourceFactory = Callable[
    [ExternalSourceSettings, aiohttp.ClientSession, CircuitBreaker, Path, str], Source
]


def _has_contact(user_agent: str) -> bool:
    return "@" in user_agent or "http://" in user_agent or "https://" in user_agent


def mediawiki(
    s: ExternalSourceSettings,
    session: aiohttp.ClientSession,
    breaker: CircuitBreaker,
    cache: Path,
    user_agent: str,
) -> Source:
    if not _has_contact(user_agent):
        # Not fatal: the service must start on a stand that sets no contact, and
        # a 403 from the site is reported as an unavailable source.
        log.warning(
            "external source %s: EXTERNAL_USER_AGENT %r has no contact;"
            " Wikimedia answers such clients with HTTP 403",
            s.name,
            user_agent,
        )
    return MediaWikiSource(
        s.name,
        session,
        s.base_url,
        breaker,
        user_agent=user_agent,
        cache_dir=cache / s.name,
        timeout_s=s.timeout_s,
        retries=s.retries,
        backoff_s=s.backoff_s,
        limit=s.limit,
    )


# A new kind of external source is one adapter and one line here.
SOURCE_KINDS: dict[str, SourceFactory] = {"mediawiki": mediawiki}


@dataclass(frozen=True, slots=True)
class Models:
    embedder: Embedder
    reranker: Reranker


async def load_models(settings: Settings, session: aiohttp.ClientSession) -> Models:
    """The reranker weights are read in a worker thread: they may need a download."""
    m = settings.models
    reranker = await asyncio.to_thread(
        load_reranker,
        m.reranker,
        m.reranker_revision,
        settings.models_dir,
        batch_size=m.batch_size,
    )
    embedder = OpenAIEmbedder(
        session,
        settings.llm_base_url,
        m.embedder,
        settings.llm_api_key,
        timeout_s=m.embedder_timeout_s,
        batch_size=m.batch_size,
    )
    return Models(embedder, reranker)


def local_retriever(settings: Settings, models: Models) -> tuple[HybridRetriever, Index]:
    index = load_index_or_empty(settings.index_dir)
    r = settings.retrieval
    retriever = HybridRetriever(
        index.chunks,
        index.vectors,
        models.embedder,
        models.reranker,
        lexical_k=r.lexical_k,
        dense_k=r.dense_k,
        rrf_k=r.rrf_k,
        rerank_candidates=r.rerank_candidates,
        rerank_chars=r.rerank_chars,
    )
    return retriever, index


def external_sources(
    settings: Settings, session: aiohttp.ClientSession, reranker: Reranker
) -> tuple[ExternalSources | None, dict[str, CircuitBreaker]]:
    ext = settings.external
    if not ext.enabled or not ext.sources:
        return None, {}
    breakers: dict[str, CircuitBreaker] = {}
    sources: dict[str, Source] = {}
    for s in ext.sources:
        factory = SOURCE_KINDS.get(s.kind)
        if factory is None:
            raise ValueError(f"external source {s.name}: unknown kind {s.kind!r}")
        breakers[s.name] = CircuitBreaker(s.breaker_failures, s.breaker_reset_s, name=s.name)
        sources[s.name] = factory(
            s, session, breakers[s.name], settings.cache_dir, settings.external_user_agent
        )
    composite = ExternalSources(
        sources,
        reranker,
        deadline_s=ext.deadline_s,
        rerank_chars=settings.retrieval.rerank_chars,
        breakers=breakers,
    )
    return composite, breakers


def chat_llm(settings: Settings, session: aiohttp.ClientSession) -> ChatCompletionsLLM:
    return ChatCompletionsLLM(
        session,
        settings.llm_base_url,
        settings.models.llm,
        settings.llm_api_key,
        timeout_s=settings.models.llm_timeout_s,
    )


def answer_pipeline(
    settings: Settings,
    local: Source,
    external: ExternalSources | None,
    llm: LLM,
    observe: Observer | None = None,
) -> AnswerPipeline:
    return AnswerPipeline(
        local=local,
        external=external,
        llm=llm,
        threshold=settings.gate.threshold,
        external_allowed=settings.external.enabled,
        context_k=settings.retrieval.context_k,
        context_chars=settings.generation.context_chars,
        deadline_s=settings.generation.deadline_s,
        observe=observe,
    )


def baseline_pipeline(settings: Settings, retriever: HybridRetriever, llm: LLM) -> AnswerPipeline:
    """The case's baseline: lexical search straight into the same model, no gate,
    no reranker, no external sources."""
    return AnswerPipeline(
        local=LexicalSource(list(retriever.by_id.values())),
        external=None,
        llm=llm,
        threshold=-math.inf,
        external_allowed=False,
        context_k=settings.retrieval.context_k,
        context_chars=settings.generation.context_chars,
    )


@asynccontextmanager
async def services(
    settings: Settings,
    observe: Observer,
    *,
    preloaded: Models | None = None,
    llm: LLM | None = None,
) -> AsyncIterator[Services]:
    async with aiohttp.ClientSession() as session:
        loaded = preloaded if preloaded is not None else await load_models(settings, session)
        external, breakers = external_sources(settings, session, loaded.reranker)
        answering = llm or chat_llm(settings, session)

        def assemble() -> tuple[AnswerPipeline, Index]:
            local, index = local_retriever(settings, loaded)
            return answer_pipeline(settings, local, external, answering, observe), index

        pipeline, index = await asyncio.to_thread(assemble)
        state = Services(
            pipeline,
            breakers,
            len(index.chunks),
            index.documents,
            external_enabled=external is not None,
            refusal_threshold=settings.gate.threshold,
        )
        lock = asyncio.Lock()

        async def reindex(data_dir: Path | None) -> IndexSummary:
            dataset = data_dir or settings.dataset_path
            if dataset is None:
                raise ValueError("no data_dir in the request and DATA_DIR is not set")
            async with lock:
                start = time.perf_counter()
                result = await build_index(
                    dataset, settings.index_dir, settings.chunking, loaded.embedder
                )
                state.pipeline, fresh = await asyncio.to_thread(assemble)
                state.chunks, state.documents = len(fresh.chunks), fresh.documents
                return IndexSummary(
                    result.documents,
                    result.chunks,
                    time.perf_counter() - start,
                    len(result.errors),
                    str(result.version_dir / "errors.json"),
                )

        state.reindex = reindex
        yield state
