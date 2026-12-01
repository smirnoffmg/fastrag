import asyncio
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from fastrag.sources.base import SourceUnavailable
from fastrag.sources.breaker import CircuitBreaker
from fastrag.sources.mediawiki import MediaWikiSource
from tests.fake_server import Handler
from tests.fake_server import serve as serve_routes

PAYLOAD = {
    "query": {
        "pages": [
            {"pageid": 2, "title": "Технический регламент", "index": 2, "extract": "Документ..."},
            {"pageid": 1, "title": "Регламент", "index": 1, "extract": "Свод правил..."},
        ]
    }
}


async def serve(handler: Handler) -> tuple[web.AppRunner, str]:
    runner, base = await serve_routes({("GET", "/w/api.php"): handler})
    return runner, base + "/w/api.php"


def source(session: aiohttp.ClientSession, url: str, tmp: Path, **kw: float) -> MediaWikiSource:
    breaker = CircuitBreaker(failure_threshold=int(kw.get("failures", 3)), reset_after=30.0)
    return MediaWikiSource(
        "ruwiki",
        session,
        url,
        breaker,
        cache_dir=tmp,
        user_agent="fastrag-test/0.1 (https://example.org; ops@example.org)",
        timeout_s=kw.get("timeout", 2.0),
        retries=int(kw.get("retries", 0)),
        backoff_s=0.0,
        limit=2,
    )


@pytest.mark.anyio
async def test_pages_come_back_in_search_order_as_external_passages(tmp_path: Path) -> None:
    seen: list[str] = []

    async def ok(request: web.Request) -> web.Response:
        seen.append(request.query["gsrsearch"])
        seen.append(request.headers["User-Agent"])
        return web.json_response(PAYLOAD)

    runner, url = await serve(ok)
    try:
        async with aiohttp.ClientSession() as session:
            passages = await source(session, url, tmp_path).search("регламент", k=2)
    finally:
        await runner.cleanup()
    assert [p.title for p in passages] == ["Регламент", "Технический регламент"]
    assert passages[0].origin == "external"
    assert passages[0].chunk_id == "ruwiki:1"
    assert seen == ["регламент", "fastrag-test/0.1 (https://example.org; ops@example.org)"]


@pytest.mark.anyio
async def test_retries_5xx_then_succeeds(tmp_path: Path) -> None:
    calls = 0

    async def flaky(request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return web.Response(status=503)
        return web.json_response(PAYLOAD)

    runner, url = await serve(flaky)
    try:
        async with aiohttp.ClientSession() as session:
            passages = await source(session, url, tmp_path, retries=1).search("q", k=2)
    finally:
        await runner.cleanup()
    assert calls == 2
    assert len(passages) == 2


@pytest.mark.anyio
async def test_timeout_raises_unavailable_and_opens_breaker(tmp_path: Path) -> None:
    async def slow(request: web.Request) -> web.Response:
        await asyncio.sleep(1.0)
        return web.json_response(PAYLOAD)

    runner, url = await serve(slow)
    try:
        async with aiohttp.ClientSession() as session:
            src = source(session, url, tmp_path, timeout=0.05, failures=1)
            with pytest.raises(SourceUnavailable):
                await src.search("q", k=2)
            assert src.breaker.snapshot()["timeouts"] == 1
            with pytest.raises(SourceUnavailable, match="circuit"):
                await src.search("other", k=2)
    finally:
        await runner.cleanup()


@pytest.mark.anyio
async def test_cached_answer_is_served_without_network(tmp_path: Path) -> None:
    async def ok(request: web.Request) -> web.Response:
        return web.json_response(PAYLOAD)

    runner, url = await serve(ok)
    async with aiohttp.ClientSession() as session:
        await source(session, url, tmp_path).search("регламент", k=2)
    await runner.cleanup()
    async with aiohttp.ClientSession() as session:
        passages = await source(session, url, tmp_path).search("регламент", k=2)
    assert len(passages) == 2
