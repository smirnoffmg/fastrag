from typing import Any

import aiohttp
import pytest
from aiohttp import web

from fastrag.adapters.models import ChatCompletionsLLM, LlamaServerReranker, OllamaEmbedder
from fastrag.generation.prompt import Prompt
from tests.fake_server import serve


@pytest.mark.anyio
async def test_ollama_embedder_sends_model_and_inputs() -> None:
    got: dict[str, Any] = {}

    async def embed(request: web.Request) -> web.Response:
        got.update(await request.json())
        return web.json_response({"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    runner, url = await serve({("POST", "/api/embed"): embed})
    try:
        async with aiohttp.ClientSession() as s:
            vectors = await OllamaEmbedder(s, url, "bge-m3").embed(["a", "b"])
    finally:
        await runner.cleanup()
    assert got["model"] == "bge-m3" and got["input"] == ["a", "b"]
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.anyio
async def test_reranker_scores_come_back_in_input_order() -> None:
    async def rerank(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            }
        )

    runner, url = await serve({("POST", "/v1/rerank"): rerank})
    try:
        async with aiohttp.ClientSession() as s:
            scores = await LlamaServerReranker(s, url).score("q", ["x", "y"])
    finally:
        await runner.cleanup()
    assert scores == [0.2, 0.9]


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
            llm = ChatCompletionsLLM(s, url + "/v1", "m", api_key="secret")
            reply = await llm.complete(Prompt("sys", "user", {}))
    finally:
        await runner.cleanup()
    assert reply == "Ответ [S1]."
    assert got["temperature"] == 0
    assert got["auth"] == "Bearer secret"
    assert [m["role"] for m in got["messages"]] == ["system", "user"]


@pytest.mark.anyio
async def test_model_errors_become_model_unavailable() -> None:
    from fastrag.ports import ModelUnavailable

    async def broken(request: web.Request) -> web.Response:
        return web.Response(status=502)

    runner, url = await serve({("POST", "/v1/rerank"): broken})
    try:
        async with aiohttp.ClientSession() as s:
            with pytest.raises(ModelUnavailable, match="502"):
                await LlamaServerReranker(s, url).score("q", ["x"])
            with pytest.raises(ModelUnavailable):
                await OllamaEmbedder(s, "http://127.0.0.1:9", "bge-m3").embed(["x"])
    finally:
        await runner.cleanup()
