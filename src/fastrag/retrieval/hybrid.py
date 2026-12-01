import asyncio
from collections.abc import Sequence

from fastrag.domain import Chunk, Passage
from fastrag.ports import Embedder, Reranker
from fastrag.retrieval.dense import DenseIndex
from fastrag.retrieval.fusion import rrf
from fastrag.retrieval.lexical import BM25


class HybridRetriever:
    """Local source: BM25 and dense search in parallel, RRF, then a cross-encoder.

    Passage.score is the reranker score: it is computed from the query-passage pair
    on the model's scale, not the corpus's, which is what the refusal gate needs.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        embedder: Embedder,
        reranker: Reranker,
        *,
        lexical_k: int,
        dense_k: int,
        rrf_k: int,
        rerank_candidates: int,
        rerank_chars: int,
    ) -> None:
        self.by_id = {c.id: c for c in chunks}
        self.lexical = BM25(chunks)
        self.dense = DenseIndex([c.id for c in chunks], vectors, embedder)
        self.reranker = reranker
        self.lexical_k, self.dense_k, self.rrf_k = lexical_k, dense_k, rrf_k
        self.rerank_candidates, self.rerank_chars = rerank_candidates, rerank_chars

    def lexical_ids(self, query: str, k: int) -> list[str]:
        return [cid for cid, _ in self.lexical.search(query, k)]

    async def search(self, query: str, k: int) -> list[Passage]:
        lexical, dense = await asyncio.gather(
            asyncio.to_thread(self.lexical.search, query, self.lexical_k),
            self.dense.search(query, self.dense_k),
        )
        fused = rrf([[c for c, _ in lexical], [c for c, _ in dense]], self.rrf_k)
        candidates = [self.by_id[cid] for cid in fused[: self.rerank_candidates]]
        if not candidates:
            return []
        scores = await self.reranker.score(
            query, [(c.title + "\n" + c.text)[: self.rerank_chars] for c in candidates]
        )
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda p: (-p[0], p[1].id))
        return [
            Passage(c.id, c.doc_id, c.title, c.locator, c.text, "local", s) for s, c in ranked[:k]
        ]
