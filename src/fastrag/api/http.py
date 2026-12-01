import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastmcp.utilities.lifespan import combine_lifespans
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest

from fastrag.api.mcp import build_mcp
from fastrag.api.schemas import AnswerOut, AskIn, CitationOut, PassageOut, Question
from fastrag.domain import Answer, Passage
from fastrag.observability import BreakerCollector, make_metrics
from fastrag.pipeline import Observer
from fastrag.sources.breaker import CircuitBreaker


class Pipeline(Protocol):
    async def ask(self, question: str) -> Answer: ...
    async def search(self, question: str) -> list[Passage]: ...


@dataclass(frozen=True, slots=True)
class Services:
    pipeline: Pipeline
    breakers: dict[str, CircuitBreaker]
    chunks: int


ServicesFactory = Callable[[Observer], AbstractAsyncContextManager[Services]]


def answer_out(a: Answer) -> AnswerOut:
    return AnswerOut(
        answer=a.text,
        citations=[CitationOut(**asdict(c)) for c in a.citations],
        refused=a.refused,
        reason=a.reason,
        external=dict(a.external),
    )


def passage_out(p: Passage) -> PassageOut:
    return PassageOut(**asdict(p))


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
        answer = await current().pipeline.ask(body.question)
        metrics.observe_answer(answer)
        status = 503 if answer.reason == "model_unavailable" else 200
        return JSONResponse(answer_out(answer).model_dump(), status_code=status)

    @app.get("/search")
    async def search(q: Question) -> list[PassageOut]:
        return [passage_out(p) for p in await current().pipeline.search(q)]

    @app.get("/health")
    async def health() -> dict[str, Any]:
        breakers = current().breakers
        return {"status": "ok", "external": {n: b.snapshot() for n, b in breakers.items()}}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        chunks = current().chunks
        return JSONResponse(
            {"ready": chunks > 0, "chunks": chunks}, status_code=200 if chunks else 503
        )

    @app.get("/metrics", include_in_schema=False)
    async def prometheus() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
