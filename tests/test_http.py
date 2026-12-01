import json
from collections.abc import AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi import FastAPI

from fastrag.api.http import Services, create_app
from fastrag.domain import Answer, Citation, Passage
from fastrag.pipeline import Observer
from fastrag.sources.breaker import CircuitBreaker


class FakePipeline:
    async def ask(self, question: str) -> Answer:
        return Answer(
            "28 дней [S1].",
            (Citation("vac#0", "vac", "Отпуск", "Раздел 2", "local"),),
            False,
            None,
            {"wikipedia": "not_used"},
        )

    async def search(self, question: str) -> list[Passage]:
        return [Passage("vac#0", "vac", "Отпуск", "Раздел 2", "текст", "local", 0.8)]


@asynccontextmanager
async def fake_services(observe: Observer) -> AsyncIterator[Services]:
    yield Services(
        pipeline=FakePipeline(), breakers={"wikipedia": CircuitBreaker(3, 30.0)}, chunks=1
    )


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


@pytest.mark.anyio
async def test_ask_returns_answer_with_citations() -> None:
    status, body = await call(create_app(fake_services), "POST", "/ask", {"question": "отпуск?"})
    assert status == 200
    assert body["refused"] is False
    assert body["citations"][0]["locator"] == "Раздел 2"
    assert body["external"] == {"wikipedia": "not_used"}


@pytest.mark.anyio
async def test_search_returns_scored_passages() -> None:
    status, body = await call(create_app(fake_services), "GET", "/search?q=отпуск")
    assert status == 200
    assert body[0]["chunk_id"] == "vac#0"


@pytest.mark.anyio
async def test_health_exposes_breaker_state_and_ready_reports_index() -> None:
    app = create_app(fake_services)
    _, health = await call(app, "GET", "/health")
    _, ready = await call(app, "GET", "/ready")
    assert health["external"]["wikipedia"]["state"] == "closed"
    assert ready == {"ready": True, "chunks": 1}


class DownPipeline(FakePipeline):
    async def ask(self, question: str) -> Answer:
        return Answer("", (), True, "model_unavailable", {})


@pytest.mark.anyio
async def test_model_unavailable_answers_503_with_the_same_body() -> None:
    @asynccontextmanager
    async def down(observe: Observer) -> AsyncIterator[Services]:
        yield Services(pipeline=DownPipeline(), breakers={}, chunks=1)

    status, body = await call(create_app(down), "POST", "/ask", {"question": "q"})
    assert status == 503
    assert body["refused"] is True
    assert body["reason"] == "model_unavailable"


@pytest.mark.anyio
async def test_ready_is_503_on_an_empty_index() -> None:
    @asynccontextmanager
    async def empty(observe: Observer) -> AsyncIterator[Services]:
        yield Services(pipeline=FakePipeline(), breakers={}, chunks=0)

    status, body = await call(create_app(empty), "GET", "/ready")
    assert status == 503
    assert body == {"ready": False, "chunks": 0}


@pytest.mark.anyio
@pytest.mark.parametrize("body", [{"question": "   "}, {"question": "x" * 2001}])
async def test_blank_or_overlong_question_is_rejected(body: dict[str, str]) -> None:
    status, _ = await call(create_app(fake_services), "POST", "/ask", body)
    assert status == 422


@pytest.mark.anyio
async def test_overlong_search_query_is_rejected() -> None:
    status, _ = await call(create_app(fake_services), "GET", "/search?q=" + "x" * 2001)
    assert status == 422
