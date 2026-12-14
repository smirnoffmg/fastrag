"""Judge-free answer metrics: they are deterministic, so they can be rerun on
every change without the noise and cost of an LLM judge."""

import re
from collections import Counter
from collections.abc import Sequence, Set

from fastrag.domain import Answer
from fastrag.generation.citations import sentence_labels

_WORD = re.compile(r"\w+")


def uncited_share(text: str) -> float:
    sentences = sentence_labels(text)
    if not sentences:
        return 0.0
    return sum(1 for _, labels in sentences if not labels) / len(sentences)


def token_f1(prediction: str, reference: str) -> float:
    pred = _WORD.findall(prediction.lower())
    ref = _WORD.findall(reference.lower())
    common = sum((Counter(pred) & Counter(ref)).values())
    if not common:
        return 0.0
    p, r = common / len(pred), common / len(ref)
    return 2 * p * r / (p + r)


def doc_citation_scores(cited: Set[str], relevant: Set[str]) -> tuple[float, float]:
    hit = len(cited & relevant)
    precision = hit / len(cited) if cited else 0.0
    recall = hit / len(relevant) if relevant else 0.0
    return precision, recall


def cited_docs(answer: Answer) -> frozenset[str]:
    return frozenset(c.doc_id for c in answer.citations)


def agreement(base: Answer, others: Sequence[Answer]) -> float:
    """Share of other runs that reach the same decision with the same cited documents."""
    if not others:
        return 1.0
    same = sum(1 for o in others if o.refused == base.refused and cited_docs(o) == cited_docs(base))
    return same / len(others)
