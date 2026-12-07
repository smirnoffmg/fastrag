from typing import Any

import aiohttp
import pytest
from aiohttp import web

from fastrag.adapters.models import ChatCompletionsLLM, OpenAIEmbedder
from fastrag.generation.prompt import Prompt
from tests.fake_server import serve


@pytest.mark.anyio
async def test_llm_uses_temperature_zero_and_bearer_key() -> None:
    got: dict[str, Any] = {}

    async def chat(request: web.Request) -> web.Response:
        got["auth"] = request.headers.get("Authorization")
        got.update(await request.json())
        return web.json_response({"choices": [{"message": {"content": "Ответ [S1]."}}]})

    runner, url = await serve({("POST", "/v1/chat/completions"): chat})
    try:
        async with aiohttp.ClientSession() as s:
            llm = ChatCompletionsLLM(s, url + "/v1", "m", api_key="secret", timeout_s=5)
            reply = await llm.complete(Prompt("sys", "user", {}))
    finally:
        await runner.cleanup()
    assert reply == "Ответ [S1]."
    assert got["temperature"] == 0
    assert got["auth"] == "Bearer secret"
    assert [m["role"] for m in got["messages"]] == ["system", "user"]


async def _chat_reply(payload: web.StreamResponse) -> str:
    async def chat(request: web.Request) -> web.StreamResponse:
        return payload

    runner, url = await serve({("POST", "/v1/chat/completions"): chat})
    try:
        async with aiohttp.ClientSession() as s:
            llm = ChatCompletionsLLM(s, url + "/v1", "m", api_key=None, timeout_s=5)
            return await llm.complete(Prompt("sys", "user", {}))
    finally:
        await runner.cleanup()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [{"message": {"content": None}}]},
        {"choices": []},
        {"error": {"message": "model not found"}},
    ],
)
async def test_malformed_llm_reply_becomes_model_unavailable(payload: Any) -> None:
    from fastrag.ports import ModelUnavailable

    with pytest.raises(ModelUnavailable):
        await _chat_reply(web.json_response(payload))


@pytest.mark.anyio
async def test_llm_reply_that_is_not_json_becomes_model_unavailable() -> None:
    from fastrag.ports import ModelUnavailable

    broken = web.Response(text="{not json", content_type="application/json")
    with pytest.raises(ModelUnavailable):
        await _chat_reply(broken)


@pytest.mark.anyio
async def test_llm_http_error_becomes_model_unavailable() -> None:
    from fastrag.ports import ModelUnavailable

    with pytest.raises(ModelUnavailable, match="502"):
        await _chat_reply(web.Response(status=502))


@pytest.mark.anyio
async def test_llm_that_hangs_past_its_timeout_becomes_model_unavailable() -> None:
    import asyncio

    from fastrag.ports import ModelUnavailable

    async def slow(request: web.Request) -> web.Response:
        await asyncio.sleep(2)
        return web.json_response({"choices": [{"message": {"content": "x"}}]})

    runner, url = await serve({("POST", "/v1/chat/completions"): slow})
    try:
        async with aiohttp.ClientSession() as s:
            llm = ChatCompletionsLLM(s, url + "/v1", "m", api_key=None, timeout_s=0.1)
            with pytest.raises(ModelUnavailable, match="Timeout"):
                await llm.complete(Prompt("sys", "user", {}))
    finally:
        await runner.cleanup()


@pytest.mark.anyio
async def test_embedder_sends_model_and_inputs_and_orders_vectors_by_index() -> None:
    got: dict[str, Any] = {}

    async def embed(request: web.Request) -> web.Response:
        got["body"] = await request.json()
        got["auth"] = request.headers.get("Authorization")
        return web.json_response(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 2.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            }
        )

    runner, url = await serve({("POST", "/v1/embeddings"): embed})
    try:
        async with aiohttp.ClientSession() as s:
            vectors = await OpenAIEmbedder(
                s, url + "/v1", "bge-m3", "key", timeout_s=5, batch_size=16
            ).embed(["a", "b"])
    finally:
        await runner.cleanup()
    assert vectors == [[1.0, 0.0], [0.0, 2.0]]
    assert got["body"] == {"model": "bge-m3", "input": ["a", "b"]}
    assert got["auth"] == "Bearer key"


@pytest.mark.anyio
async def test_embedder_splits_long_input_into_batches() -> None:
    sizes: list[int] = []

    async def embed(request: web.Request) -> web.Response:
        inputs = (await request.json())["input"]
        sizes.append(len(inputs))
        return web.json_response(
            {"data": [{"index": i, "embedding": [float(i)]} for i in range(len(inputs))]}
        )

    runner, url = await serve({("POST", "/v1/embeddings"): embed})
    try:
        async with aiohttp.ClientSession() as s:
            vectors = await OpenAIEmbedder(
                s, url + "/v1", "m", None, timeout_s=5, batch_size=2
            ).embed(["a", "b", "c", "d", "e"])
    finally:
        await runner.cleanup()
    assert sizes == [2, 2, 1]
    assert len(vectors) == 5


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        {"data": [{"index": 0, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 5, "embedding": [2.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": ["x"]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [float("nan")]}]},
        {"error": {"message": "model not found"}},
    ],
)
async def test_malformed_embedding_reply_becomes_model_unavailable(payload: Any) -> None:
    from fastrag.ports import ModelUnavailable

    async def embed(request: web.Request) -> web.Response:
        return web.json_response(payload)

    runner, url = await serve({("POST", "/v1/embeddings"): embed})
    try:
        async with aiohttp.ClientSession() as s:
            with pytest.raises(ModelUnavailable):
                await OpenAIEmbedder(s, url + "/v1", "m", None, timeout_s=5, batch_size=16).embed(
                    ["a", "b"]
                )
    finally:
        await runner.cleanup()


@pytest.mark.anyio
async def test_embedder_that_is_down_becomes_model_unavailable() -> None:
    from fastrag.ports import ModelUnavailable

    async with aiohttp.ClientSession() as s:
        with pytest.raises(ModelUnavailable):
            await OpenAIEmbedder(
                s, "http://127.0.0.1:9/v1", "m", None, timeout_s=1, batch_size=16
            ).embed(["a"])
