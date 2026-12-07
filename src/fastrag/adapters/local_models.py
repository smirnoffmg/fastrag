"""The reranking model runs inside the service, on CPU.

Embeddings and generation come from the stand's OpenAI-compatible endpoint, but
no such endpoint serves a cross-encoder, so this public model is pinned by name
and revision and downloaded on first start (or read from MODELS_DIR). One lock
serialises inference: torch on CPU already uses every core for a single batch.
"""

import asyncio
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

from fastrag.ports import ModelUnavailable


class PairScorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]], **kw: Any) -> Any: ...


class LocalReranker:
    def __init__(self, model: PairScorer, *, batch_size: int) -> None:
        self.model, self.batch_size = model, batch_size
        self._lock = asyncio.Lock()

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        async with self._lock:
            try:
                raw = await asyncio.to_thread(
                    self.model.predict,
                    [(query, t) for t in texts],
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )
                scores = [float(x) for x in raw]
            except Exception as e:
                raise ModelUnavailable(f"reranker: {type(e).__name__}: {e}") from e
        # A default score for a missing text would pass or fail the gate by accident.
        if len(scores) != len(texts) or not all(math.isfinite(s) for s in scores):
            raise ModelUnavailable(f"reranker: bad scores for {len(texts)} texts")
        return scores


def load_reranker(
    name: str, revision: str, models_dir: Path | None, *, batch_size: int
) -> LocalReranker:
    import torch
    from sentence_transformers import CrossEncoder

    # Raw logits, the scale the refusal threshold was measured on; the default
    # sigmoid would squash every confident score towards 1.
    model = CrossEncoder(
        name,
        revision=revision,
        cache_folder=str(models_dir) if models_dir else None,
        device="cpu",
        activation_fn=torch.nn.Identity(),
    )
    return LocalReranker(cast(PairScorer, model), batch_size=batch_size)
