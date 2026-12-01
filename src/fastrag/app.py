"""Composition root: the only place that knows which adapters stand behind the ports."""

import math
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp

from fastrag.adapters.models import ChatCompletionsLLM, LlamaServerReranker, OllamaEmbedder
from fastrag.api.http import Services
from fastrag.config import ExternalSourceSettings, Settings
from fastrag.generation.llm import LLM
from fastrag.indexing.build import load_index_or_empty
from fastrag.pipeline import AnswerPipeline, Observer
from fastrag.ports import Reranker, Source
from fastrag.retrieval.hybrid import HybridRetriever
from fastrag.retrieval.lexical import LexicalSource
from fastrag.sources.breaker import CircuitBreaker
from fastrag.sources.external import ExternalSources
from fastrag.sources.mediawiki import MediaWikiSource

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
        raise ValueError(
            f"external source {s.name}: EXTERNAL_USER_AGENT {user_agent!r} has no contact;"
            " Wikimedia answers such clients with HTTP 403"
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


def local_retriever(
    settings: Settings, session: aiohttp.ClientSession, reranker: Reranker
) -> tuple[HybridRetriever, int]:
    index = load_index_or_empty(settings.index_dir)
    r = settings.retrieval
    retriever = HybridRetriever(
        index.chunks,
        index.vectors,
        OllamaEmbedder(
            session,
            settings.embedder_url,
            settings.models.embedder,
            timeout_s=settings.models.embedder_timeout_s,
        ),
        reranker,
        lexical_k=r.lexical_k,
        dense_k=r.dense_k,
        rrf_k=r.rrf_k,
        rerank_candidates=r.rerank_candidates,
        rerank_chars=r.rerank_chars,
    )
    return retriever, len(index.chunks)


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


def reranker(settings: Settings, session: aiohttp.ClientSession) -> LlamaServerReranker:
    return LlamaServerReranker(
        session, settings.reranker_url, timeout_s=settings.models.reranker_timeout_s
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
async def services(settings: Settings, observe: Observer) -> AsyncIterator[Services]:
    async with aiohttp.ClientSession() as session:
        rerank = reranker(settings, session)
        local, chunks = local_retriever(settings, session, rerank)
        external, breakers = external_sources(settings, session, rerank)
        pipeline = answer_pipeline(settings, local, external, chat_llm(settings, session), observe)
        yield Services(pipeline, breakers, chunks)
