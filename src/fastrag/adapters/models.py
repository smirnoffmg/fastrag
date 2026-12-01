"""Model adapters over HTTP: ollama embeddings, llama-server reranking,
and any OpenAI-compatible chat completions endpoint for generation."""

from collections.abc import Sequence
from typing import Any

import aiohttp

from fastrag.generation.prompt import Prompt
from fastrag.ports import ModelUnavailable


async def _post(session: aiohttp.ClientSession, url: str, body: Any, **kw: Any) -> Any:
    try:
        async with session.post(url, json=body, **kw) as resp:
            resp.raise_for_status()
            return await resp.json()
    except (aiohttp.ClientError, TimeoutError) as e:
        raise ModelUnavailable(f"{url}: {type(e).__name__}: {e}") from e


class OllamaEmbedder:
    def __init__(self, session: aiohttp.ClientSession, base_url: str, model: str) -> None:
        self.session, self.url, self.model = session, base_url.rstrip("/") + "/api/embed", model

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = await _post(self.session, self.url, {"model": self.model, "input": list(texts)})
        vectors: list[list[float]] = out["embeddings"]
        if len(vectors) != len(texts):
            raise ValueError(f"got {len(vectors)} embeddings for {len(texts)} inputs")
        return vectors


class LlamaServerReranker:
    def __init__(self, session: aiohttp.ClientSession, base_url: str) -> None:
        self.session, self.url = session, base_url.rstrip("/") + "/v1/rerank"

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        out = await _post(self.session, self.url, {"query": query, "documents": list(texts)})
        scores = [0.0] * len(texts)
        for r in out["results"]:
            scores[r["index"]] = float(r["relevance_score"])
        return scores


class ChatCompletionsLLM:
    def __init__(
        self, session: aiohttp.ClientSession, base_url: str, model: str, api_key: str | None
    ) -> None:
        self.session = session
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def complete(self, prompt: Prompt) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
        }
        out = await _post(self.session, self.url, body, headers=self.headers)
        content: str = out["choices"][0]["message"]["content"]
        return content
