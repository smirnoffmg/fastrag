"""Evaluation on the dev set: retrieval and answers are scored apart,
because a wrong answer alone does not say whether search missed the document
or the model misused it (Huyen, AI Engineering, p. 266).

Dev set: JSON Lines, one object per question:
{"id": "q1", "question": "...", "relevant_docs": ["regl.md"], "answerable": true,
 "answer": "reference answer, optional", "paraphrases": ["optional rewording", "..."]}
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from fastrag.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


@dataclass(frozen=True, slots=True)
class DevItem:
    id: str
    question: str
    relevant_docs: frozenset[str]
    answerable: bool
    reference: str | None = None
    paraphrases: tuple[str, ...] = ()


def read_dev_set(path: Path) -> list[DevItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            items.append(
                DevItem(
                    raw["id"],
                    raw["question"],
                    frozenset(raw.get("relevant_docs", [])),
                    bool(raw.get("answerable", True)),
                    raw.get("answer"),
                    tuple(raw.get("paraphrases", [])),
                )
            )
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


def refusal_scores(items: Sequence[DevItem], refused: Mapping[str, bool]) -> dict[str, float]:
    tp = sum(1 for i in items if refused[i.id] and not i.answerable)
    fp = sum(1 for i in items if refused[i.id] and i.answerable)
    fn = sum(1 for i in items if not refused[i.id] and not i.answerable)
    return {
        "refusal_precision": tp / (tp + fp) if tp + fp else 0.0,
        "refusal_recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def compare_rankers(
    items: Sequence[DevItem], rankers: Mapping[str, Mapping[str, Sequence[str]]], k: int
) -> dict[str, dict[str, float]]:
    return {name: retrieval_scores(items, r, k) for name, r in rankers.items()}
