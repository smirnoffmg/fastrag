import pytest

from fastrag.domain import Answer, Citation, Passage
from fastrag.evaluation.judge import Judge
from fastrag.evaluation.run import DevItem
from fastrag.evaluation.runner import run_system, summarize
from fastrag.generation.prompt import Prompt

VAC = Passage("vac.md#0", "vac.md", "vac", "Отпуск", "Ежегодный отпуск 28 дней.", "local", 0.9)


def answered(text: str, *docs: str) -> Answer:
    cites = tuple(Citation(f"{d}#0", d, d, "", "local") for d in docs)
    return Answer(text, cites, False, None, {}, (VAC,))


REFUSED = Answer("", (), True, "insufficient_evidence", {}, ())


class Asker:
    def __init__(self, answers: dict[str, Answer]) -> None:
        self.answers = answers
        self.asked: list[str] = []
        self.external: list[bool] = []

    async def ask(self, question: str, *, external: bool = True) -> Answer:
        self.asked.append(question)
        self.external.append(external)
        return self.answers[question]


ITEMS = [
    DevItem("q1", "Сколько дней отпуск?", frozenset({"vac.md"}), True, "28 календарных дней"),
    DevItem("q2", "Курс биткоина?", frozenset(), False),
    DevItem("q3", "Суточные?", frozenset({"trip.md"}), True, "700 рублей"),
]


@pytest.mark.anyio
async def test_metrics_and_error_categories_without_judge() -> None:
    asker = Asker(
        {
            "Сколько дней отпуск?": answered("28 календарных дней [S1].", "vac.md"),
            "Курс биткоина?": answered("Около ста тысяч долларов.", "vac.md"),
            "Суточные?": REFUSED,
        }
    )
    results = await run_system(
        "final",
        asker,
        ITEMS,
        judge=None,
        retrieved={"q1": ["vac.md"], "q2": [], "q3": ["x.md"]},
        k=5,
    )
    by_id = {r.item_id: r for r in results}
    assert by_id["q1"].metrics["token_f1"] == 1.0
    assert by_id["q1"].metrics["cited_doc_precision"] == 1.0
    assert by_id["q1"].errors == []
    assert set(by_id["q2"].errors) == {"answered_unanswerable", "uncited_claims"}
    assert set(by_id["q3"].errors) == {"false_refusal", "retrieval_miss"}

    s = summarize(results)["final"]
    assert s["refusal_precision"] == 0.0
    assert s["refusal_recall"] == 0.0
    assert s["false_refusal_rate"] == 0.5
    assert s["answered_unanswerable_rate"] == 1.0
    assert s["token_f1"] == 1.0


class ScriptedJudgeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    async def complete(self, prompt: Prompt) -> str:
        return self.replies.pop(0)


@pytest.mark.anyio
async def test_judge_gives_correctness_and_citation_recall_and_precision() -> None:
    asker = Asker(
        {
            "Сколько дней отпуск?": answered(
                "Отпуск 28 дней [S1]. Его можно не брать [S1].", "vac.md"
            )
        }
    )
    judge = Judge(ScriptedJudgeLLM("CORRECT", "SUPPORTED", "NOT_SUPPORTED"))
    [r] = await run_system("final", asker, ITEMS[:1], judge=judge, retrieved=None, k=5)
    assert r.metrics["judge_correct"] == 1.0
    assert r.metrics["citation_recall"] == 0.5
    assert r.metrics["citation_precision"] == 0.5
    assert r.metrics["unsupported_share"] == 0.5
    assert "unsupported_claims" in r.errors


@pytest.mark.anyio
async def test_paraphrases_and_repeats_measure_stability() -> None:
    item = DevItem(
        "q1", "Сколько дней отпуск?", frozenset({"vac.md"}), True, None, ("Длительность отпуска?",)
    )
    asker = Asker(
        {
            "Сколько дней отпуск?": answered("28 дней [S1].", "vac.md"),
            "Длительность отпуска?": REFUSED,
        }
    )
    [r] = await run_system(
        "final", asker, [item], judge=None, retrieved=None, k=5, repeats=2, robustness=True
    )
    assert r.metrics["paraphrase_agreement"] == 0.0
    assert r.metrics["repeat_agreement"] == 1.0
    assert "unstable_paraphrase" in r.errors
    assert asker.asked.count("Сколько дней отпуск?") == 2


UNAVAILABLE = Answer("", (), True, "model_unavailable", {}, ())


@pytest.mark.anyio
async def test_model_failure_is_kept_out_of_refusal_metrics() -> None:
    asker = Asker(
        {
            "Сколько дней отпуск?": answered("28 календарных дней [S1].", "vac.md"),
            "Курс биткоина?": UNAVAILABLE,
            "Суточные?": UNAVAILABLE,
        }
    )
    results = await run_system("final", asker, ITEMS, judge=None, retrieved=None, k=5)
    by_id = {r.item_id: r for r in results}
    assert by_id["q2"].errors == ["model_unavailable"]
    assert by_id["q3"].errors == ["model_unavailable"]

    s = summarize(results)["final"]
    assert s["model_unavailable"] == 2
    assert "refusal_recall" not in s
    assert "answered_unanswerable_rate" not in s
    assert s["false_refusal_rate"] == 0.0


@pytest.mark.anyio
async def test_refusal_scores_are_absent_when_they_are_undefined() -> None:
    asker = Asker({"Сколько дней отпуск?": answered("28 календарных дней [S1].", "vac.md")})
    [r] = await run_system("final", asker, ITEMS[:1], judge=None, retrieved=None, k=5)
    s = summarize([r])["final"]
    assert "refusal_recall" not in s
    assert "refusal_precision" not in s
    assert s["model_unavailable"] == 0


@pytest.mark.anyio
async def test_single_run_reports_no_repeat_agreement() -> None:
    asker = Asker({"Сколько дней отпуск?": answered("28 дней [S1].", "vac.md")})
    [r] = await run_system(
        "final", asker, ITEMS[:1], judge=None, retrieved=None, k=5, repeats=1, robustness=True
    )
    assert "repeat_agreement" not in r.metrics


@pytest.mark.anyio
async def test_repeat_that_hit_a_model_failure_is_not_counted_as_instability() -> None:
    class Flaky(Asker):
        async def ask(self, question: str, *, external: bool = True) -> Answer:
            self.asked.append(question)
            return answered("28 дней [S1].", "vac.md") if len(self.asked) == 1 else UNAVAILABLE

    [r] = await run_system(
        "final", Flaky({}), ITEMS[:1], judge=None, retrieved=None, k=5, repeats=2, robustness=True
    )
    assert "repeat_agreement" not in r.metrics
    assert "unstable_repeat" not in r.errors


@pytest.mark.anyio
async def test_each_item_is_asked_with_its_own_external_flag() -> None:
    local_only = DevItem(
        "q1", "Сколько дней отпуск?", frozenset({"vac.md"}), True, None, ("Отпуск?",), False
    )
    wide = DevItem("q2", "Суточные?", frozenset({"trip.md"}), True, None, (), True)
    asker = Asker(
        {
            "Сколько дней отпуск?": answered("28 дней [S1].", "vac.md"),
            "Отпуск?": answered("28 дней [S1].", "vac.md"),
            "Суточные?": REFUSED,
        }
    )
    await run_system(
        "final",
        asker,
        [local_only, wide],
        judge=None,
        retrieved=None,
        k=5,
        repeats=2,
        robustness=True,
    )
    assert asker.asked == [
        "Сколько дней отпуск?",
        "Сколько дней отпуск?",
        "Отпуск?",
        "Суточные?",
        "Суточные?",
    ]
    assert asker.external == [False, False, False, True, True]
