from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from fastrag.evaluation.runner import ItemResult

ANSWER_COLUMNS = (
    "judge_correct",
    "token_f1",
    "cited_doc_precision",
    "cited_doc_recall",
    "citation_recall",
    "citation_precision",
    "unsupported_share",
    "uncited_share",
    "refusal_precision",
    "refusal_recall",
    "false_refusal_rate",
    "answered_unanswerable_rate",
    "repeat_agreement",
    "paraphrase_agreement",
    "model_unavailable",
)

COUNT_COLUMNS = {"model_unavailable"}


def _cell(scores: Mapping[str, float], column: str) -> str:
    if column not in scores:
        return "—"
    return str(int(scores[column])) if column in COUNT_COLUMNS else f"{scores[column]:.3f}"


def _table(rows: Mapping[str, Mapping[str, float]], columns: Sequence[str]) -> list[str]:
    used = [c for c in columns if any(c in r for r in rows.values())]
    lines = ["| система | " + " | ".join(used) + " |", "| --- |" + " --- |" * len(used)]
    for name, scores in rows.items():
        cells = [_cell(scores, c) for c in used]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def render_report(
    retrieval: Mapping[str, Mapping[str, float]],
    answers: Mapping[str, Mapping[str, float]],
    results: Sequence[ItemResult],
    *,
    judged: bool,
) -> str:
    retrieval_columns = list(dict.fromkeys(m for r in retrieval.values() for m in r))
    lines = ["# Оценка fastrag", "", "## Поиск", "", *_table(retrieval, retrieval_columns), ""]
    lines += ["## Ответы", "", *_table(answers, ANSWER_COLUMNS), ""]
    if not judged:
        lines += [
            "Прогон без LLM-судьи: верность ответа оценена только token-F1, "
            "подтверждённость утверждений не оценена.",
            "",
        ]
    else:
        lines += ["Вердикты LLM-судьи перед защитой выборочно проверить вручную.", ""]
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in results:
        counts[r.system].update(r.errors)
    lines += ["## Ошибки по категориям", ""]
    for system, counter in counts.items():
        lines += [f"### {system}", "", "| категория | случаев |", "| --- | --- |"]
        lines += [f"| {category} | {n} |" for category, n in counter.most_common()]
        if not counter:
            lines.append("| — | 0 |")
        lines.append("")
    lines.append("Случаи целиком — в `errors.jsonl`; из них выбирают 5–10 для разбора.")
    return "\n".join(lines) + "\n"


def error_rows(results: Sequence[ItemResult]) -> list[dict[str, Any]]:
    return [
        {
            "system": r.system,
            "id": r.item_id,
            "question": r.question,
            "errors": r.errors,
            "answer": r.answer.text,
            "refused": r.answer.refused,
            "reason": r.answer.reason,
            "cited_docs": sorted({c.doc_id for c in r.answer.citations}),
            "evidence": [p.chunk_id for p in r.answer.evidence],
            "external": dict(r.answer.external),
            "metrics": r.metrics,
        }
        for r in results
        if r.errors
    ]
