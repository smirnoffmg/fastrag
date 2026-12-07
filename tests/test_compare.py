import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from fastrag.config import ChunkingSettings, RetrievalSettings
from fastrag.evaluation.compare import (
    FusionOrder,
    Matrix,
    RerankerSpec,
    Row,
    compare,
    read_matrix,
    render_table,
    write_outputs,
)
from fastrag.evaluation.run import DevItem

RETRIEVAL = RetrievalSettings(
    lexical_k=10, dense_k=10, rrf_k=60, rerank_candidates=10, rerank_chars=1500, context_k=5
)


class ConstantEmbedder:
    """Vectors say nothing, so dense search cannot find the answer."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.batches.append(len(texts))
        return [[1.0, 0.0] for _ in texts]


class MarkerReranker:
    """Oracle: the fragment with the marker is the best one."""

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [10.0 if "маркер" in t else 0.0 for t in texts]


class FakeTracker:
    def __init__(self) -> None:
        self.runs: list[tuple[str, Mapping[str, str], Mapping[str, float]]] = []

    def log_run(
        self,
        name: str,
        params: Mapping[str, str],
        metrics: Mapping[str, float],
        artifacts: Mapping[str, Any],
    ) -> str:
        self.runs.append((name, params, metrics))
        return "run"


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "A-1.txt").write_text("Отпуск составляет 28 календарных дней.", encoding="utf-8")
    (d / "A-2.txt").write_text("Больничный оплачивается по справке маркер.", encoding="utf-8")
    (d / "A-3.txt").write_text("Командировка оформляется приказом.", encoding="utf-8")
    return d


ITEMS = [DevItem("q1", "Сколько отпуск?", frozenset({"A-1"}), True)]
HARD = [DevItem("q2", "Как оплатить больничный?", frozenset({"A-2"}), True)]


async def run(
    docs: Path, tmp_path: Path, items: list[DevItem], *, tracker: FakeTracker | None = None
) -> tuple[Any, ConstantEmbedder]:
    embedder = ConstantEmbedder()
    matrix = Matrix(("e1",), (RerankerSpec("r1", "rev"),))
    rows = await compare(
        items,
        docs,
        tmp_path / "work",
        matrix,
        make_embedder=lambda name: embedder,
        make_reranker=lambda spec: MarkerReranker(),
        chunking=ChunkingSettings(1600, 200),
        retrieval=RETRIEVAL,
        k=5,
        tracker=tracker,
    )
    return rows, embedder


@pytest.mark.anyio
async def test_rows_cover_bm25_dense_fusion_and_each_reranker(docs: Path, tmp_path: Path) -> None:
    rows, _ = await run(docs, tmp_path, ITEMS)
    assert [r.system for r in rows] == [
        "BM25",
        "dense · e1",
        "hybrid (RRF) · e1",
        "hybrid + r1 · e1",
    ]


@pytest.mark.anyio
async def test_the_oracle_reranker_puts_the_marked_fragment_first(
    docs: Path, tmp_path: Path
) -> None:
    rows, _ = await run(docs, tmp_path, HARD)
    by = {r.system: r.scores for r in rows}
    assert by["hybrid + r1 · e1"]["mrr"] == 1.0
    assert by["hybrid + r1 · e1"]["hit@5"] == 1.0


@pytest.mark.anyio
async def test_each_embedder_indexes_the_corpus_once(docs: Path, tmp_path: Path) -> None:
    _, embedder = await run(docs, tmp_path, ITEMS)
    assert [b for b in embedder.batches if b > 1] == [3]


@pytest.mark.anyio
async def test_rows_carry_latency_and_index_time(docs: Path, tmp_path: Path) -> None:
    rows, _ = await run(docs, tmp_path, ITEMS)
    for row in rows:
        assert row.scores["latency_ms"] >= 0
    assert "index_s" not in rows[0].scores
    assert rows[1].scores["index_s"] >= 0


@pytest.mark.anyio
async def test_every_row_is_logged_with_its_parameters(docs: Path, tmp_path: Path) -> None:
    tracker = FakeTracker()
    await run(docs, tmp_path, ITEMS, tracker=tracker)
    names = [n for n, _, _ in tracker.runs]
    assert names == ["BM25", "dense · e1", "hybrid (RRF) · e1", "hybrid + r1 · e1"]
    _, params, metrics = tracker.runs[3]
    assert (params["embedder"], params["reranker"], params["reranker_revision"]) == (
        "e1",
        "r1",
        "rev",
    )
    assert "hit_at_5" in metrics and "latency_ms" in metrics


@pytest.mark.anyio
async def test_fusion_order_keeps_the_given_order() -> None:
    assert await FusionOrder().score("q", ["a", "b", "c"]) == [3.0, 2.0, 1.0]


def test_matrix_is_read_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "compare.toml"
    path.write_text(
        '[[embedders]]\nname = "bge-m3"\n[[embedders]]\nname = "nomic-embed-text"\n'
        '[[rerankers]]\nname = "BAAI/x"\nrevision = "abc"\n',
        encoding="utf-8",
    )
    assert read_matrix(path) == Matrix(
        ("bge-m3", "nomic-embed-text"), (RerankerSpec("BAAI/x", "abc"),)
    )


def test_matrix_without_embedders_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "compare.toml"
    path.write_text('[[rerankers]]\nname = "x"\nrevision = "r"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="embedders"):
        read_matrix(path)


@pytest.mark.anyio
async def test_table_is_markdown_with_the_best_value_per_column_in_bold(
    docs: Path, tmp_path: Path
) -> None:
    rows, _ = await run(docs, tmp_path, HARD)
    table = render_table(rows, k=5)
    lines = table.splitlines()
    assert lines[0].startswith(
        "| система | hit@5 | recall@5 | mrr | ndcg@5 | задержка, мс | индекс, с |"
    )
    assert any(line.startswith("| hybrid + r1 · e1 | **1.000**") for line in lines)
    assert lines[2].startswith("| BM25 |") and lines[2].endswith("— |")


def test_outputs_are_written_and_returned_as_artifacts(tmp_path: Path) -> None:
    rows = [Row("BM25", None, None, {"hit@5": 1.0, "mrr": 0.5})]
    artifacts = write_outputs(tmp_path / "out", rows, k=5)
    written = (tmp_path / "out" / "compare.md").read_text(encoding="utf-8")
    assert written == artifacts["compare.md"] == render_table(rows, k=5)
    assert (tmp_path / "out" / "compare.json").exists()
    assert artifacts["compare.json"]["BM25"]["mrr"] == 0.5


def test_committed_matrix_pins_every_reranker_to_a_revision() -> None:
    matrix = read_matrix(Path(__file__).parent.parent / "compare.toml")
    assert matrix.embedders == ("bge-m3", "nomic-embed-text", "snowflake-arctic-embed2")
    assert len(matrix.rerankers) == 4
    assert all(re.fullmatch(r"[0-9a-f]{40}", r.revision) for r in matrix.rerankers)
