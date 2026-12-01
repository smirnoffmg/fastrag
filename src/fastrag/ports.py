"""Contracts between the core and the outside world: models and sources."""

from collections.abc import Sequence
from typing import Protocol

from fastrag.domain import Passage


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    async def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class Source(Protocol):
    async def search(self, query: str, k: int) -> list[Passage]: ...


class ModelUnavailable(RuntimeError):
    """An embedding, reranking or generation model did not answer."""
