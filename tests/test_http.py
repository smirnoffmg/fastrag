import json
from collections.abc import AsyncIterator, Callable, MutableMapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI

from fastrag.api.http import IndexSummary, Services, create_app
from fastrag.domain import Answer, Citation, Passage, SourceStatus
from fastrag.pipeline import Observer
from fastrag.sources.breaker import CircuitBreaker

VAC = Passage("A-HR-001#0", "A-HR-001", "Отпуск", "Раздел 2", "28 календарных дней", "local", 0.8)
WIKI = Passage(
    "wikipedia:7",
    "wikipedia:7",
    "Отпуск",
    "https://ru.wikipedia.org/wiki/Отпуск",
    "Текст",
    "external",
    0.4,
)


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool, int | None]] = []
        self.external: dict[str, SourceStatus] = {}

    async def ask(
        self, question: str, *, external: bool = True, top_k: int | None = None
    ) -> Answer:
        self.calls.append((question, external, top_k))
        return Answer(
            "28 дней [S1].",
            (Citation(VAC.chunk_id, "A-HR-001", "Отпуск", "Раздел 2", "local"),),
            False,
            None,
            self.external if external else {},
            (VAC,),
            (VAC, WIKI),
        )

    async def search(self, question: str) -> list[Passage]:
        return [VAC]


async def reindex_stub(data_dir: Path | None) -> IndexSummary:
    if data_dir is not None and str(data_dir) == "/missing":
        raise FileNotFoundError("/missing is not a directory")
    return IndexSummary(
        documents=30,
        chunks=420,
        elapsed_sec=1.5,
        documents_failed=2,
        errors_report="/index/v1/errors.json",
    )


def make_services(
    pipeline: FakePipeline | None = None, *, chunks: int = 420, documents: int = 30
) -> Callable[[Observer], AbstractAsyncContextManager[Services]]:
    @asynccontextmanager
    async def factory(observe: Observer) -> AsyncIterator[Services]:
        yield Services(
            pipeline=pipeline or FakePipeline(),
            breakers={"wikipedia": CircuitBreaker(3, 30.0)},
            chunks=chunks,
            documents=documents,
            external_enabled=True,
            reindex=reindex_stub,
            refusal_threshold=-0.972,
        )

    return factory


fake_services = make_services()


async def call(
    app: FastAPI, method: str, path: str, body: Any = None, *, text: bool = False
) -> tuple[int, Any]:
    """Drive the ASGI app directly, with its lifespan, without an HTTP client."""
    raw = json.dumps(body).encode() if body is not None else b""
    path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "headers": [(b"content-type", b"application/json")],
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "root_path": "",
    }
    sent = False
    out: dict[str, Any] = {"body": b""}

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            out["status"] = message["status"]
        elif message["type"] == "http.response.body":
            out["body"] += message.get("body", b"")

    async with app.router.lifespan_context(app):
        await app(scope, receive, send)
    return out["status"], out["body"].decode() if text else json.loads(out["body"])


async def call_in_lifespan(
    app: FastAPI, method: str, path: str, body: Any = None, *, text: bool = False
) -> tuple[int, Any]:
    """Same as call, inside a lifespan the caller already holds."""
    raw = json.dumps(body).encode() if body is not None else b""
    path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "headers": [(b"content-type", b"application/json")],
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "root_path": "",
    }
    sent = False
    out: dict[str, Any] = {"body": b""}

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            out["status"] = message["status"]
        elif message["type"] == "http.response.body":
            out["body"] += message.get("body", b"")

    await app(scope, receive, send)
    return out["status"], out["body"].decode() if text else json.loads(out["body"])


@pytest.mark.anyio
async def test_ask_defaults_to_local_only_with_five_candidates() -> None:
    pipeline = FakePipeline()
    status, body = await call(
        create_app(make_services(pipeline)), "POST", "/ask", {"question": "отпуск?"}
    )
    assert status == 200
    assert pipeline.calls == [("отпуск?", False, 5)]
    assert body["status"] == "answered"
    assert body["external_source"] == {"used": False, "status": "disabled"}


@pytest.mark.anyio
async def test_answered_body_has_sources_with_excerpts_and_retrieved_with_rank() -> None:
    status, body = await call(
        create_app(fake_services), "POST", "/ask", {"question": "отпуск?", "top_k": 7}
    )
    assert status == 200
    assert body["answer"] == "28 дней [S1]."
    assert body["sources"] == [
        {
            "doc_id": "A-HR-001",
            "source_type": "local",
            "excerpt": "28 календарных дней",
            "url": None,
            "chunk_id": "A-HR-001#0",
        }
    ]
    assert [(r["rank"], r["doc_id"], r["source_type"]) for r in body["retrieved"]] == [
        (1, "A-HR-001", "local"),
        (2, "Отпуск", "external"),
    ]
    assert body["retrieved"][0]["score"] == 0.8


@pytest.mark.anyio
async def test_retrieved_names_the_chunk_the_title_and_the_external_link() -> None:
    _, body = await call(create_app(fake_services), "POST", "/ask", {"question": "отпуск?"})
    assert [(r["chunk_id"], r["title"], r["section"], r["url"]) for r in body["retrieved"]] == [
        ("A-HR-001#0", "Отпуск", "Раздел 2", None),
        ("wikipedia:7", "Отпуск", None, "https://ru.wikipedia.org/wiki/Отпуск"),
    ]


@pytest.mark.anyio
async def test_external_mode_reports_the_source_status() -> None:
    pipeline = FakePipeline()
    pipeline.external = {"wikipedia": "ok"}
    body = (
        await call(
            create_app(make_services(pipeline)),
            "POST",
            "/ask",
            {"question": "q", "mode": "local_plus_external"},
        )
    )[1]
    assert pipeline.calls == [("q", True, 5)]
    assert body["external_source"] == {"used": True, "status": "ok"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        ({"a": "unavailable"}, "unavailable"),
        ({"a": "timeout", "b": "unavailable"}, "timeout"),
        ({"a": "ok", "b": "timeout"}, "ok"),
        ({}, "disabled"),
    ],
)
async def test_source_statuses_collapse_to_one_contract_value(
    statuses: dict[str, SourceStatus], expected: str
) -> None:
    pipeline = FakePipeline()
    pipeline.external = statuses
    _, body = await call(
        create_app(make_services(pipeline)),
        "POST",
        "/ask",
        {"question": "q", "mode": "local_plus_external"},
    )
    assert body["external_source"]["status"] == expected
    assert body["external_source"]["used"] is (expected == "ok")


class RefusingPipeline(FakePipeline):
    reason: str = "insufficient_evidence"

    async def ask(
        self, question: str, *, external: bool = True, top_k: int | None = None
    ) -> Answer:
        return Answer("", (), True, self.reason, {}, (), (VAC,))  # type: ignore[arg-type]


@pytest.mark.anyio
@pytest.mark.parametrize("reason", ["insufficient_evidence", "no_valid_citations"])
async def test_refusal_keeps_retrieved_and_is_http_200(reason: str) -> None:
    pipeline = RefusingPipeline()
    pipeline.reason = reason
    status, body = await call(
        create_app(make_services(pipeline)), "POST", "/ask", {"question": "q"}
    )
    assert status == 200
    assert body["status"] == "insufficient_evidence"
    assert body["sources"] == []
    assert [r["doc_id"] for r in body["retrieved"]] == ["A-HR-001"]


@pytest.mark.anyio
async def test_model_unavailable_is_status_error_with_503_and_a_message() -> None:
    pipeline = RefusingPipeline()
    pipeline.reason = "model_unavailable"
    status, body = await call(
        create_app(make_services(pipeline)), "POST", "/ask", {"question": "q"}
    )
    assert status == 503
    assert body["status"] == "error"
    assert "model_unavailable" in body["error_message"]
    assert [r["doc_id"] for r in body["retrieved"]] == ["A-HR-001"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "q", "mode": "sideways"},
        {"question": "q", "top_k": 0},
        {"question": "q", "top_k": 51},
    ],
)
async def test_invalid_ask_is_rejected(body: dict[str, object]) -> None:
    status, _ = await call(create_app(fake_services), "POST", "/ask", body)
    assert status == 422


@pytest.mark.anyio
async def test_root_serves_the_question_page_that_posts_to_ask() -> None:
    status, page = await call(create_app(fake_services), "GET", "/", text=True)
    assert status == 200
    assert page.lstrip().lower().startswith("<!doctype html>")
    assert 'fetch("/ask"' in page


@pytest.mark.anyio
async def test_health_has_the_contract_fields() -> None:
    status, body = await call(create_app(fake_services), "GET", "/health")
    assert status == 200
    assert body["status"] == "ok"
    assert body["index_ready"] is True
    assert body["documents_indexed"] == 30
    assert body["external_enabled"] is True
    assert body["external"]["wikipedia"]["state"] == "closed"


@pytest.mark.anyio
async def test_health_reports_the_refusal_threshold() -> None:
    _, body = await call(create_app(fake_services), "GET", "/health")
    assert body["refusal_threshold"] == -0.972


@pytest.mark.anyio
async def test_health_is_200_with_index_ready_false_on_an_empty_index() -> None:
    status, body = await call(create_app(make_services(chunks=0, documents=0)), "GET", "/health")
    assert status == 200
    assert (body["index_ready"], body["documents_indexed"]) == (False, 0)


@pytest.mark.anyio
async def test_index_reports_documents_chunks_and_time() -> None:
    app = create_app(fake_services)
    for body in (None, {}, {"data_dir": "/data/b"}):
        status, out = await call(app, "POST", "/index", body)
        assert status == 200
        assert out == {
            "status": "ok",
            "documents_indexed": 30,
            "chunks_indexed": 420,
            "elapsed_sec": 1.5,
            "documents_failed": 2,
            "errors_report": "/index/v1/errors.json",
        }


@pytest.mark.anyio
async def test_index_of_a_missing_directory_is_a_400_with_a_message() -> None:
    status, out = await call(create_app(fake_services), "POST", "/index", {"data_dir": "/missing"})
    assert status == 400
    assert out["status"] == "error"
    assert "/missing" in out["error_message"]


@pytest.mark.anyio
async def test_search_returns_scored_passages() -> None:
    status, body = await call(create_app(fake_services), "GET", "/search?q=отпуск")
    assert status == 200
    assert body[0]["chunk_id"] == "A-HR-001#0"


@pytest.mark.anyio
async def test_overlong_search_query_is_rejected() -> None:
    status, _ = await call(create_app(fake_services), "GET", "/search?q=" + "x" * 2001)
    assert status == 422
