import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastmcp.utilities.lifespan import combine_lifespans
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

from fastrag.api.excerpt import focused_excerpt
from fastrag.api.mcp import build_mcp
from fastrag.api.schemas import (
    AnswerOut,
    AnswerStatus,
    AskIn,
    ErrorOut,
    ExternalSourceOut,
    IndexIn,
    IndexOut,
    PassageOut,
    Question,
    RetrievedOut,
    SourceOut,
)
from fastrag.domain import Answer, Passage, SourceStatus
from fastrag.generation.citations import labels_in, sentence_labels
from fastrag.observability import BreakerCollector, make_metrics
from fastrag.pipeline import Observer
from fastrag.ports import ModelUnavailable
from fastrag.sources.breaker import CircuitBreaker

EXCERPT_CHARS = 500
ExternalStatus = Mapping[str, SourceStatus]


class Pipeline(Protocol):
    async def ask(
        self, question: str, *, external: bool = True, top_k: int | None = None
    ) -> Answer: ...
    async def search(self, question: str) -> list[Passage]: ...


@dataclass(frozen=True, slots=True)
class IndexSummary:
    documents: int
    chunks: int
    elapsed_sec: float
    documents_failed: int
    errors_report: str


Reindex = Callable[[Path | None], Awaitable[IndexSummary]]


@dataclass(slots=True)
class Services:
    """What the endpoints reach. Reindexing swaps pipeline and counts in place."""

    pipeline: Pipeline
    breakers: dict[str, CircuitBreaker]
    chunks: int
    documents: int = 0
    external_enabled: bool = False
    reindex: Reindex | None = None
    refusal_threshold: float | None = None


ServicesFactory = Callable[[Observer], AbstractAsyncContextManager[Services]]


def _excerpt(text: str) -> str:
    return text[:EXCERPT_CHARS]


def _doc_id(p: Passage) -> str:
    # An external page has no file name; the contract allows its title there.
    return p.doc_id if p.origin == "local" else p.title


def external_source_out(statuses: ExternalStatus) -> ExternalSourceOut:
    """One status for all sources: a single working source is enough for «ok»."""
    values = set(statuses.values()) - {"not_used"}
    if "ok" in values:
        return ExternalSourceOut(used=True, status="ok")
    if "timeout" in values:
        return ExternalSourceOut(used=False, status="timeout")
    if "unavailable" in values:
        return ExternalSourceOut(used=False, status="unavailable")
    return ExternalSourceOut(used=False, status="disabled")


def _claims(answer: str, count: int) -> list[list[str]]:
    """Answer sentences per citation. Citations follow the order in which their
    labels first appear in the answer, so the n-th distinct label is the n-th."""
    order = list(dict.fromkeys(labels_in(answer)))
    claims: list[list[str]] = [[] for _ in range(count)]
    for sentence, labels in sentence_labels(answer):
        for label in dict.fromkeys(labels):
            i = order.index(label)
            if i < count:
                claims[i].append(sentence)
    return claims


def answer_out(a: Answer) -> AnswerOut:
    by_chunk = {p.chunk_id: p for p in a.evidence}
    claims = _claims(a.text, len(a.citations))
    sources = [
        SourceOut(
            doc_id=c.doc_id if c.origin == "local" else c.title,
            source_type=c.origin,
            excerpt=focused_excerpt(by_chunk[c.chunk_id].text, claims[i], EXCERPT_CHARS),
            url=c.locator if c.origin == "external" else None,
            chunk_id=c.chunk_id,
        )
        for i, c in enumerate(a.citations)
    ]
    retrieved = [
        RetrievedOut(
            doc_id=_doc_id(p),
            source_type=p.origin,
            rank=rank,
            score=p.score,
            excerpt=_excerpt(p.text),
            chunk_id=p.chunk_id,
            title=p.title,
            section=p.locator or None if p.origin == "local" else None,
            url=p.locator if p.origin == "external" else None,
        )
        for rank, p in enumerate(a.retrieved, start=1)
    ]
    status: AnswerStatus = "answered"
    error: str | None = None
    if a.reason == "model_unavailable":
        status, error = "error", "model_unavailable: the generation or ranking model did not answer"
    elif a.refused:
        status = "insufficient_evidence"
    return AnswerOut(
        status=status,
        answer=a.text,
        sources=sources,
        retrieved=retrieved,
        external_source=external_source_out(a.external),
        error_message=error,
    )


def passage_out(p: Passage) -> PassageOut:
    return PassageOut(**asdict(p))


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        ErrorOut(status="error", error_message=message).model_dump(), status_code=status_code
    )


def create_app(services: ServicesFactory, registry: CollectorRegistry | None = None) -> FastAPI:
    holder: dict[str, Services] = {}
    registry = registry if registry is not None else CollectorRegistry()
    metrics = make_metrics(registry)

    def current() -> Services:
        return holder["services"]

    mcp_app = build_mcp(current, metrics.observe_answer).http_app(path="/")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with services(metrics.observe_stage) as s:
            holder["services"] = s
            collector = BreakerCollector(s.breakers) if s.breakers else None
            if collector:
                registry.register(collector)
            try:
                yield
            finally:
                if collector:
                    registry.unregister(collector)
                holder.clear()

    app = FastAPI(title="fastrag", lifespan=combine_lifespans(lifespan, mcp_app.lifespan))
    app.mount("/mcp", mcp_app)

    @app.middleware("http")
    async def time_requests(request: Request, call_next: Any) -> Response:
        start = time.perf_counter()
        status = 500
        try:
            response: Response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.requests.labels(route=path, method=request.method, status=str(status)).observe(
                time.perf_counter() - start
            )

    @app.post("/ask", response_model=AnswerOut)
    async def ask(body: AskIn) -> JSONResponse:
        answer = await current().pipeline.ask(
            body.question, external=body.mode == "local_plus_external", top_k=body.top_k
        )
        metrics.observe_answer(answer)
        out = answer_out(answer)
        return JSONResponse(out.model_dump(), status_code=503 if out.status == "error" else 200)

    @app.post("/index", response_model=IndexOut)
    async def index(body: IndexIn | None = None) -> JSONResponse:
        reindex = current().reindex
        if reindex is None:
            return _error(501, "indexing is not configured")
        data_dir = Path(body.data_dir) if body and body.data_dir else None
        try:
            summary = await reindex(data_dir)
        except (OSError, ValueError) as e:
            return _error(400, str(e))
        except ModelUnavailable as e:
            return _error(503, str(e))
        return JSONResponse(
            IndexOut(
                status="ok",
                documents_indexed=summary.documents,
                chunks_indexed=summary.chunks,
                elapsed_sec=summary.elapsed_sec,
                documents_failed=summary.documents_failed,
                errors_report=summary.errors_report,
            ).model_dump()
        )

    page = (files("fastrag.api") / "ui.html").read_text(encoding="utf-8")

    @app.get("/", include_in_schema=False)
    async def ui() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/search")
    async def search(q: Question) -> list[PassageOut]:
        return [passage_out(p) for p in await current().pipeline.search(q)]

    @app.get("/health")
    async def health() -> dict[str, Any]:
        s = current()
        return {
            "status": "ok",
            "index_ready": s.chunks > 0,
            "documents_indexed": s.documents,
            "external_enabled": s.external_enabled,
            "external": {n: b.snapshot() for n, b in s.breakers.items()},
            "refusal_threshold": s.refusal_threshold,
        }

    @app.get("/metrics", include_in_schema=False)
    async def prometheus() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
