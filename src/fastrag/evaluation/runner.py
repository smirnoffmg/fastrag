"""Answer-level evaluation of one system on the dev set.

Each answer gets judge-free metrics, optional judge verdicts and error
categories; the categories feed the error analysis the case asks for.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Protocol

from fastrag.domain import Answer
from fastrag.evaluation.answers import (
    agreement,
    cited_docs,
    doc_citation_scores,
    token_f1,
    uncited_share,
)
from fastrag.evaluation.judge import Judge
from fastrag.evaluation.run import DevItem
from fastrag.generation.citations import sentence_labels


class Asker(Protocol):
    async def ask(self, question: str, *, external: bool) -> Answer: ...


@dataclass(frozen=True, slots=True)
class ItemResult:
    system: str
    item_id: str
    question: str
    answerable: bool
    answer: Answer
    metrics: dict[str, float]
    errors: list[str]


async def judge_citations(judge: Judge, answer: Answer) -> tuple[float, float]:
    """Citation recall: share of sentences supported by the fragments they cite
    (an uncited sentence is unsupported). Citation precision: share of single
    citations that support their sentence on their own. A simplified form of
    Liu et al., 2023: a sentence with one citation reuses its recall verdict."""
    sentences = sentence_labels(answer.text)
    texts = {f"S{i + 1}": p.text for i, p in enumerate(answer.evidence)}
    supported = cited = cited_ok = 0
    for sentence, labels in sentences:
        known = list(dict.fromkeys(label for label in labels if label in texts))
        ok = bool(known) and await judge.supported(sentence, [texts[label] for label in known])
        supported += ok
        if len(known) == 1:
            cited, cited_ok = cited + 1, cited_ok + ok
        else:
            for label in known:
                cited += 1
                cited_ok += await judge.supported(sentence, [texts[label]])
    recall = supported / len(sentences) if sentences else 0.0
    precision = cited_ok / cited if cited else 0.0
    return recall, precision


def _model_failed(answer: Answer) -> bool:
    """A model outage says nothing about how the system decides, so it is kept
    out of every behavioural metric and counted on its own."""
    return answer.reason == "model_unavailable"


async def score_item(
    item: DevItem,
    answer: Answer,
    *,
    retrieved: Sequence[str] | None,
    judge: Judge | None,
    k: int,
) -> tuple[dict[str, float], list[str]]:
    if _model_failed(answer):
        return {}, ["model_unavailable"]
    metrics: dict[str, float] = {"refused": float(answer.refused)}
    errors: list[str] = []
    if retrieved is not None and item.answerable:
        hit = any(d in item.relevant_docs for d in retrieved[:k])
        metrics["retrieval_hit"] = float(hit)
        if not hit:
            errors.append("retrieval_miss")
    if answer.refused:
        if item.answerable:
            errors.append("false_refusal")
        return metrics, errors

    if not item.answerable:
        errors.append("answered_unanswerable")
    metrics["uncited_share"] = uncited_share(answer.text)
    if metrics["uncited_share"] > 0:
        errors.append("uncited_claims")
    if item.answerable:
        plain = " ".join(s for s, _ in sentence_labels(answer.text))
        if item.reference:
            metrics["token_f1"] = token_f1(plain, item.reference)
        precision, recall = doc_citation_scores(cited_docs(answer), item.relevant_docs)
        metrics["cited_doc_precision"], metrics["cited_doc_recall"] = precision, recall
        if precision == 0.0:
            errors.append("wrong_source")
    if judge is not None:
        if item.answerable and item.reference:
            correct = await judge.correct(item.question, item.reference, answer.text)
            metrics["judge_correct"] = float(correct)
            if not correct:
                errors.append("incorrect")
        recall, precision = await judge_citations(judge, answer)
        metrics["citation_recall"], metrics["citation_precision"] = recall, precision
        metrics["unsupported_share"] = 1.0 - recall
        if recall < 1.0:
            errors.append("unsupported_claims")
    return metrics, errors


async def run_system(
    name: str,
    asker: Asker,
    items: Sequence[DevItem],
    *,
    judge: Judge | None,
    retrieved: Mapping[str, Sequence[str]] | None,
    k: int,
    repeats: int = 1,
    robustness: bool = False,
) -> list[ItemResult]:
    results = []
    for item in items:
        answer = await asker.ask(item.question, external=item.external)
        metrics, errors = await score_item(
            item, answer, retrieved=retrieved[item.id] if retrieved else None, judge=judge, k=k
        )
        if robustness and not _model_failed(answer):
            again = [
                await asker.ask(item.question, external=item.external) for _ in range(repeats - 1)
            ]
            reworded = [await asker.ask(p, external=item.external) for p in item.paraphrases]
            for key, others, error in (
                ("repeat_agreement", again, "unstable_repeat"),
                ("paraphrase_agreement", reworded, "unstable_paraphrase"),
            ):
                usable = [o for o in others if not _model_failed(o)]
                if usable:
                    metrics[key] = agreement(answer, usable)
                    if metrics[key] < 1.0:
                        errors.append(error)
        results.append(
            ItemResult(name, item.id, item.question, item.answerable, answer, metrics, errors)
        )
    return results


def summarize(results: Sequence[ItemResult]) -> dict[str, dict[str, float]]:
    by_system: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by_system[r.system].append(r)
    table: dict[str, dict[str, float]] = {}
    for system, rows in by_system.items():
        values: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            for key, value in r.metrics.items():
                if key != "refused":
                    values[key].append(value)
        summary = {key: fmean(v) for key, v in values.items()}
        scored = [r for r in rows if not _model_failed(r.answer)]
        summary["model_unavailable"] = len(rows) - len(scored)
        answerable = [r for r in scored if r.answerable]
        unanswerable = [r for r in scored if not r.answerable]
        refused_ok = sum(1 for r in unanswerable if r.answer.refused)
        refused_all = sum(1 for r in scored if r.answer.refused)
        # An undefined ratio is left out rather than reported as 0.
        if refused_all:
            summary["refusal_precision"] = refused_ok / refused_all
        if unanswerable:
            summary["refusal_recall"] = refused_ok / len(unanswerable)
            summary["answered_unanswerable_rate"] = 1.0 - summary["refusal_recall"]
        if answerable:
            false_refusals = sum(1 for r in answerable if r.answer.refused)
            summary["false_refusal_rate"] = false_refusals / len(answerable)
        table[system] = summary
    return table
