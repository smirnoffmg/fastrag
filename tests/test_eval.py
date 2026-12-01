import json
from pathlib import Path

import pytest

from fastrag.evaluation.run import DevItem, doc_ranking, read_dev_set, retrieval_scores


def test_chunk_ranking_becomes_document_ranking_keeping_first_position() -> None:
    assert doc_ranking(["a.md#3", "b.md#0", "a.md#1", "c.md#2"]) == ["a.md", "b.md", "c.md"]


def test_retrieval_scores_average_over_answerable_questions_only() -> None:
    items = [
        DevItem("1", "q1", frozenset({"a.md"}), True),
        DevItem("2", "q2", frozenset({"b.md"}), True),
        DevItem("3", "q3", frozenset(), False),
    ]
    rankings = {"1": ["a.md", "x.md"], "2": ["x.md", "b.md"], "3": ["a.md"]}
    s = retrieval_scores(items, rankings, k=5)
    assert s == {"recall@5": 1.0, "mrr": 0.75, "ndcg@5": (1 + 1 / 1.584962500721156) / 2}


def write_dev(tmp: Path, *rows: dict[str, object]) -> Path:
    path = tmp / "dev.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def test_dev_set_is_read_with_defaults(tmp_path: Path) -> None:
    [item] = read_dev_set(
        write_dev(tmp_path, {"id": "q1", "question": "?", "relevant_docs": ["a"]})
    )
    assert item == DevItem("q1", "?", frozenset({"a"}), True)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"id": "q1", "question": "?", "relevant_docs": "c.md"}, "relevant_docs"),
        ({"id": "q1", "question": "?", "answerable": "false"}, "answerable"),
        ({"id": "q1", "question": "?", "paraphrases": "перефраз"}, "paraphrases"),
        ({"id": "q1", "question": ""}, "question"),
        ({"id": 1, "question": "?"}, "id"),
        ({"question": "?"}, "id"),
        ({"id": "q1", "question": "?", "answer": 28}, "answer"),
    ],
)
def test_malformed_dev_item_fails_with_its_line(
    tmp_path: Path, row: dict[str, object], message: str
) -> None:
    path = write_dev(tmp_path, {"id": "q0", "question": "?"}, row)
    with pytest.raises(ValueError, match=rf"dev.jsonl:2: .*{message}"):
        read_dev_set(path)


def test_duplicate_dev_ids_fail(tmp_path: Path) -> None:
    path = write_dev(tmp_path, {"id": "q1", "question": "a"}, {"id": "q1", "question": "b"})
    with pytest.raises(ValueError, match="dev.jsonl:2: duplicate id 'q1'"):
        read_dev_set(path)
