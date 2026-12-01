"""Model adapters over HTTP: ollama embeddings, llama-server reranking,
and any OpenAI-compatible chat completions endpoint for generation.

Every failure to get a usable reply, including a reply of the wrong shape,
becomes ModelUnavailable, so the pipeline refuses instead of answering 500."""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import aiohttp

from fastrag.generation.prompt import Prompt
from fastrag.ports import ModelUnavailable


async def _post(
    session: aiohttp.ClientSession, url: str, body: Any, timeout_s: float, **kw: Any
) -> Any:
    try:
        async with session.post(
            url, json=body, timeout=aiohttp.ClientTimeout(total=timeout_s), **kw
        ) as resp:
            resp.raise_for_status()
            return await resp.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as e:
        raise ModelUnavailable(f"{url}: {type(e).__name__}: {e}") from e


@contextmanager
def _reply_of(url: str) -> Iterator[None]:
    try:
        yield
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ModelUnavailable(f"{url}: malformed reply: {type(e).__name__}: {e}") from e


class OllamaEmbedder:
    def __init__(
        self, session: aiohttp.ClientSession, base_url: str, model: str, *, timeout_s: float
    ) -> None:
        self.session, self.url, self.model = session, base_url.rstrip("/") + "/api/embed", model
        self.timeout_s = timeout_s

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        body = {"model": self.model, "input": list(texts)}
        out = await _post(self.session, self.url, body, self.timeout_s)
        with _reply_of(self.url):
            vectors: list[list[float]] = out["embeddings"]
            if len(vectors) != len(texts):
                raise ValueError(f"got {len(vectors)} embeddings for {len(texts)} inputs")
        return vectors


class LlamaServerReranker:
    def __init__(self, session: aiohttp.ClientSession, base_url: str, *, timeout_s: float) -> None:
        self.session, self.url = session, base_url.rstrip("/") + "/v1/rerank"
        self.timeout_s = timeout_s

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        body = {"query": query, "documents": list(texts)}
        out = await _post(self.session, self.url, body, self.timeout_s)
        with _reply_of(self.url):
            # A default score for a missing document would pass or fail the gate
            # by accident, so the reply must score every document exactly once.
            scores: dict[int, float] = {}
            for r in out["results"]:
                index, score = int(r["index"]), float(r["relevance_score"])
                if not 0 <= index < len(texts) or index in scores or not math.isfinite(score):
                    raise ValueError(f"bad result {r!r} for {len(texts)} documents")
                scores[index] = score
            if len(scores) != len(texts):
                raise ValueError(f"scored {len(scores)} of {len(texts)} documents")
        return [scores[i] for i in range(len(texts))]


class ChatCompletionsLLM:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        model: str,
        api_key: str | None,
        *,
        timeout_s: float,
    ) -> None:
        self.session = session
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout_s = timeout_s

    async def complete(self, prompt: Prompt) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
        }
        out = await _post(self.session, self.url, body, self.timeout_s, headers=self.headers)
        with _reply_of(self.url):
            content = out["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError(f"content is {type(content).__name__}, not str")
        return content
