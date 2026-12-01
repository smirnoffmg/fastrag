"""Evaluation on the dev set: retrieval and answers are scored apart,
because a wrong answer alone does not say whether search missed the document
or the model misused it (Huyen, AI Engineering, p. 266).

Dev set: JSON Lines, one object per question:
{"id": "q1", "question": "...", "relevant_docs": ["regl.md"], "answerable": true,
 "answer": "reference answer, optional", "paraphrases": ["optional rewording", "..."]}
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from fastrag.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


@dataclass(frozen=True, slots=True)
class DevItem:
    id: str
    question: str
    relevant_docs: frozenset[str]
    answerable: bool
    reference: str | None = None
    paraphrases: tuple[str, ...] = ()


def _field[T](raw: Mapping[str, Any], key: str, default: T, check: Callable[[Any], bool]) -> T:
    value = raw.get(key, default)
    if not check(value):
        raise ValueError(f"field {key!r} has a wrong value {value!r}")
    return value  # type: ignore[no-any-return]


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _dev_item(raw: Any) -> DevItem:
    if not isinstance(raw, dict):
        raise ValueError("a line must be a JSON object")
    if "id" not in raw:
        raise ValueError("field 'id' is missing")
    return DevItem(
        _field(raw, "id", "", lambda v: isinstance(v, str) and v != ""),
        _field(raw, "question", "", lambda v: isinstance(v, str) and v.strip() != ""),
        frozenset(_field(raw, "relevant_docs", [], _strings)),
        _field(raw, "answerable", True, lambda v: isinstance(v, bool)),
        _field(raw, "answer", None, lambda v: v is None or isinstance(v, str)),
        tuple(_field(raw, "paraphrases", [], _strings)),
    )


def read_dev_set(path: Path) -> list[DevItem]:
    """Strict: a wrong type here would not crash later, it would skew the metrics."""
    items: list[DevItem] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = _dev_item(json.loads(line))
        except ValueError as e:
            raise ValueError(f"{path.name}:{n}: {e}") from e
        if item.id in seen:
            raise ValueError(f"{path.name}:{n}: duplicate id {item.id!r}")
        seen.add(item.id)
        items.append(item)
    return items


def doc_ranking(chunk_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(cid.rsplit("#", 1)[0] for cid in chunk_ids))


def retrieval_scores(
    items: Sequence[DevItem], rankings: Mapping[str, Sequence[str]], k: int
) -> dict[str, float]:
    answerable = [i for i in items if i.answerable]
    if not answerable:
        return {}
    return {
        f"recall@{k}": fmean(recall_at_k(rankings[i.id], i.relevant_docs, k) for i in answerable),
        "mrr": fmean(reciprocal_rank(rankings[i.id], i.relevant_docs) for i in answerable),
        f"ndcg@{k}": fmean(ndcg_at_k(rankings[i.id], i.relevant_docs, k) for i in answerable),
    }


def compare_rankers(
    items: Sequence[DevItem], rankers: Mapping[str, Mapping[str, Sequence[str]]], k: int
) -> dict[str, dict[str, float]]:
    return {name: retrieval_scores(items, r, k) for name, r in rankers.items()}
