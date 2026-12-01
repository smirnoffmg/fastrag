import math
from collections.abc import Sequence

from fastrag.ports import Embedder


def _unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


class DenseIndex:
    def __init__(self, ids: Sequence[str], vectors: Sequence[Sequence[float]], embedder: Embedder):
        self.ids = list(ids)
        self.vectors = [_unit(v) for v in vectors]
        self.embedder = embedder

    async def search(self, query: str, k: int) -> list[tuple[str, float]]:
        [q] = await self.embedder.embed([query])
        qu = _unit(q)
        scored = [
            (sum(a * b for a, b in zip(qu, v, strict=True)), cid)
            for cid, v in zip(self.ids, self.vectors, strict=True)
        ]
        scored.sort(key=lambda p: (-p[0], p[1]))
        return [(cid, s) for s, cid in scored[:k]]
