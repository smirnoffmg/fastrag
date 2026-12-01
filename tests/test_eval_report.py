from fastrag.domain import Answer, Citation
from fastrag.evaluation.report import error_rows, render_report
from fastrag.evaluation.runner import ItemResult


def result(system: str, item: str, errors: list[str], refused: bool = False) -> ItemResult:
    answer = Answer(
        "" if refused else "28 дней [S1].",
        () if refused else (Citation("vac.md#0", "vac.md", "vac", "Отпуск", "local"),),
        refused,
        "insufficient_evidence" if refused else None,
        {"wikipedia": "not_used"},
    )
    return ItemResult(system, item, f"вопрос {item}", True, answer, {"token_f1": 0.5}, errors)


def test_report_has_retrieval_answers_and_error_counts() -> None:
    results = [result("final", "q1", []), result("final", "q2", ["false_refusal"], refused=True)]
    md = render_report(
        {"bm25 (baseline)": {"recall@5": 0.5}, "hybrid + rerank": {"recall@5": 0.9}},
        {"final": {"token_f1": 0.5, "refusal_recall": 1.0}},
        results,
        judged=False,
    )
    assert "| bm25 (baseline) | 0.500 |" in md
    assert "| final |" in md and "0.500" in md
    assert "| false_refusal | 1 |" in md
    assert "без LLM-судьи" in md


def test_error_rows_keep_only_cases_with_errors_and_what_is_needed_to_read_them() -> None:
    rows = error_rows([result("final", "q1", []), result("final", "q2", ["false_refusal"], True)])
    assert len(rows) == 1
    assert rows[0]["id"] == "q2"
    assert rows[0]["errors"] == ["false_refusal"]
    assert rows[0]["refused"] is True
    assert rows[0]["external"] == {"wikipedia": "not_used"}
