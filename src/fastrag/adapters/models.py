"""Generation and embeddings through any OpenAI-compatible endpoint (ollama, vLLM, a gateway).

Every failure to get a usable reply, including a reply of the wrong shape,
becomes ModelUnavailable, so the pipeline answers status "error" instead of 500."""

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


class OpenAIEmbedder:
    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        model: str,
        api_key: str | None,
        *,
        timeout_s: float,
        batch_size: int,
    ) -> None:
        self.session = session
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout_s = timeout_s
        self.batch_size = batch_size

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(await self._batch(list(texts[i : i + self.batch_size])))
        return vectors

    async def _batch(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.model, "input": texts}
        out = await _post(self.session, self.url, body, self.timeout_s, headers=self.headers)
        with _reply_of(self.url):
            by_index: dict[int, list[float]] = {}
            for item in out["data"]:
                index = int(item["index"])
                vector = [float(x) for x in item["embedding"]]
                if not 0 <= index < len(texts) or index in by_index:
                    raise ValueError(f"bad index {index} for {len(texts)} inputs")
                if not all(math.isfinite(x) for x in vector):
                    raise ValueError("non-finite value in an embedding")
                by_index[index] = vector
            if len(by_index) != len(texts):
                raise ValueError(f"got {len(by_index)} embeddings for {len(texts)} inputs")
        return [by_index[i] for i in range(len(texts))]
