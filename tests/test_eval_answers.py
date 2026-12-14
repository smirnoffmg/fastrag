import math

from fastrag.domain import Answer, Citation
from fastrag.evaluation.answers import (
    agreement,
    doc_citation_scores,
    token_f1,
    uncited_share,
)
from fastrag.generation.citations import sentence_labels


def test_labels_attach_to_their_sentence_even_after_the_full_stop() -> None:
    text = (
        "Отпуск 28 дней [S1]. Перенос согласуют за две недели. [S2] Суточные 700 рублей [S3][S1]."
    )
    assert sentence_labels(text) == [
        ("Отпуск 28 дней.", ["S1"]),
        ("Перенос согласуют за две недели.", ["S2"]),
        ("Суточные 700 рублей.", ["S3", "S1"]),
    ]


def test_uncited_share_counts_sentences_without_labels() -> None:
    assert uncited_share("Отпуск 28 дней [S1]. Это удобно.") == 0.5
    assert uncited_share("") == 0.0


def test_token_f1_is_squad_style_overlap() -> None:
    assert token_f1("28 календарных дней", "28 календарных дней") == 1.0
    p, r = 2 / 4, 2 / 3
    assert math.isclose(
        token_f1("отпуск 28 рабочих дней", "28 календарных дней"), 2 * p * r / (p + r)
    )
    assert token_f1("", "28 дней") == 0.0


def test_doc_citation_scores() -> None:
    assert doc_citation_scores({"a", "x"}, {"a", "b"}) == (0.5, 0.5)
    assert doc_citation_scores(set(), {"a"}) == (0.0, 0.0)


def answer(refused: bool, docs: tuple[str, ...], text: str = "t") -> Answer:
    cites = tuple(Citation(f"{d}#0", d, d, "", "local") for d in docs)
    return Answer(text, cites, refused, "insufficient_evidence" if refused else None, {})


def test_agreement_compares_decision_and_cited_documents() -> None:
    base = answer(False, ("a",))
    others = [answer(False, ("a",)), answer(False, ("b",)), answer(True, ())]
    assert agreement(base, others) == 1 / 3
    assert agreement(base, []) == 1.0


def test_citation_lists_attach_every_label_to_the_sentence() -> None:
    assert sentence_labels("Отпуск 28 дней [S1, s2]. Суточные 700 рублей. [S3; S1]") == [
        ("Отпуск 28 дней.", ["S1", "S2"]),
        ("Суточные 700 рублей.", ["S3", "S1"]),
    ]
