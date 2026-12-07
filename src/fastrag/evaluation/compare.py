"""Retrieval comparison across embedders and rerankers, for the defence table.

Every row is one way to find documents: BM25 alone, dense search of one
embedder, its fusion with BM25, and the fusion reranked by each cross-encoder.
Retrieval needs no LLM, so rows are cheap, repeatable and comparable. The
corpus is embedded once per embedder; each row is also logged as an MLflow run.
"""

import asyncio
import json
import re
import statistics
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastrag.config import ChunkingSettings, RetrievalSettings
from fastrag.evaluation.run import DevItem, doc_ranking, retrieval_scores
from fastrag.evaluation.tracking import ExperimentTracker
from fastrag.indexing.build import build_index, load_index
from fastrag.ports import Embedder, Reranker
from fastrag.retrieval.hybrid import HybridRetriever

NO_PROGRESS: Callable[[str], None] = lambda _: None  # noqa: E731


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    name: str
    revision: str


@dataclass(frozen=True, slots=True)
class Matrix:
    embedders: tuple[str, ...]
    rerankers: tuple[RerankerSpec, ...]


@dataclass(frozen=True, slots=True)
class Row:
    system: str
    embedder: str | None
    reranker: str | None
    scores: dict[str, float]


class FusionOrder:
    """No reranker: the fused order stays as it is."""

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(texts) - i) for i in range(len(texts))]


def read_matrix(path: Path) -> Matrix:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    embedders = tuple(str(e["name"]) for e in raw.get("embedders", []))
    if not embedders:
        raise ValueError(f"{path.name}: no [[embedders]]")
    rerankers = tuple(
        RerankerSpec(str(r["name"]), str(r["revision"])) for r in raw.get("rerankers", [])
    )
    return Matrix(embedders, rerankers)


def _slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


async def _measure(
    items: Sequence[DevItem],
    search: Callable[[str], Any],
    k: int,
    scores_extra: Mapping[str, float],
) -> dict[str, float]:
    rankings: dict[str, list[str]] = {}
    times: list[float] = []
    for item in items:
        start = time.perf_counter()
        ids = await search(item.question)
        times.append((time.perf_counter() - start) * 1000)
        rankings[item.id] = doc_ranking(ids)
    scores = retrieval_scores(items, rankings, k)
    scores["latency_ms"] = statistics.median(times) if times else 0.0
    return {**scores, **scores_extra}


async def compare(
    items: Sequence[DevItem],
    dataset: Path,
    work_dir: Path,
    matrix: Matrix,
    *,
    make_embedder: Callable[[str], Embedder],
    make_reranker: Callable[[RerankerSpec], Reranker],
    chunking: ChunkingSettings,
    retrieval: RetrievalSettings,
    k: int,
    tracker: ExperimentTracker | None = None,
    progress: Callable[[str], None] = NO_PROGRESS,
) -> list[Row]:
    depth = k * 4
    rows: list[Row] = []
    rerankers: dict[RerankerSpec, Reranker] = {}

    def record(row: Row, spec: RerankerSpec | None) -> None:
        rows.append(row)
        progress(f"{row.system}: " + ", ".join(f"{m}={v:.3f}" for m, v in row.scores.items()))
        if tracker is None:
            return
        params = {
            "embedder": row.embedder or "none",
            "reranker": spec.name if spec else "none",
            "reranker_revision": spec.revision if spec else "none",
            "dev_questions": str(len(items)),
            "k": str(k),
            "chunking.max_chars": str(chunking.max_chars),
            "chunking.overlap_chars": str(chunking.overlap_chars),
            "retrieval.rrf_k": str(retrieval.rrf_k),
            "retrieval.rerank_candidates": str(retrieval.rerank_candidates),
        }
        metrics = {m.replace("@", "_at_"): v for m, v in row.scores.items()}
        tracker.log_run(row.system, params, metrics, {})

    def retriever(index_dir: Path, embedder: Embedder, reranker: Reranker) -> HybridRetriever:
        index = load_index(index_dir)
        return HybridRetriever(
            index.chunks,
            index.vectors,
            embedder,
            reranker,
            lexical_k=retrieval.lexical_k,
            dense_k=retrieval.dense_k,
            rrf_k=retrieval.rrf_k,
            rerank_candidates=retrieval.rerank_candidates,
            rerank_chars=retrieval.rerank_chars,
        )

    for n, name in enumerate(matrix.embedders):
        embedder = make_embedder(name)
        index_dir = work_dir / f"index-{_slug(name)}"
        progress(f"embedder {name}: indexing {dataset}")
        start = time.perf_counter()
        await build_index(dataset, index_dir, chunking, embedder)
        index_s = {"index_s": time.perf_counter() - start}

        fused = retriever(index_dir, embedder, FusionOrder())
        if n == 0:

            async def lexical(q: str, r: HybridRetriever = fused) -> list[str]:
                return await asyncio.to_thread(r.lexical_ids, q, depth)

            record(Row("BM25", None, None, await _measure(items, lexical, k, {})), None)

        async def dense(q: str, r: HybridRetriever = fused) -> list[str]:
            return [cid for cid, _ in await r.dense.search(q, depth)]

        async def fusion(q: str, r: HybridRetriever = fused) -> list[str]:
            return [p.chunk_id for p in await r.search(q, depth)]

        record(Row(f"dense · {name}", name, None, await _measure(items, dense, k, index_s)), None)
        record(
            Row(f"hybrid (RRF) · {name}", name, None, await _measure(items, fusion, k, index_s)),
            None,
        )
        for spec in matrix.rerankers:
            if spec not in rerankers:
                progress(f"reranker {spec.name}: loading")
                rerankers[spec] = make_reranker(spec)
            reranked = retriever(index_dir, embedder, rerankers[spec])

            async def rerank(q: str, r: HybridRetriever = reranked) -> list[str]:
                return [p.chunk_id for p in await r.search(q, depth)]

            record(
                Row(
                    f"hybrid + {spec.name.rsplit('/', 1)[-1]} · {name}",
                    name,
                    spec.name,
                    await _measure(items, rerank, k, index_s),
                ),
                spec,
            )
    return rows


def render_table(rows: Sequence[Row], k: int) -> str:
    quality = [f"hit@{k}", f"recall@{k}", "mrr", f"ndcg@{k}"]
    best = {c: max((r.scores[c] for r in rows if c in r.scores), default=None) for c in quality}
    header = ["система", *quality, "задержка, мс", "индекс, с"]
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " --- |" * (len(header) - 1)]
    for row in rows:
        cells = []
        for c in quality:
            if c not in row.scores:
                cells.append("—")
                continue
            text = f"{row.scores[c]:.3f}"
            cells.append(f"**{text}**" if row.scores[c] == best[c] else text)
        latency = row.scores.get("latency_ms")
        index = row.scores.get("index_s")
        cells.append("—" if latency is None else f"{latency:.0f}")
        cells.append("—" if index is None else f"{index:.0f}")
        lines.append(f"| {row.system} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, rows: Sequence[Row], k: int) -> dict[str, Any]:
    table = render_table(rows, k)
    scores = {row.system: row.scores for row in rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.md").write_text(table, encoding="utf-8")
    (out / "compare.json").write_text(
        json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"compare.md": table, "compare.json": scores}
