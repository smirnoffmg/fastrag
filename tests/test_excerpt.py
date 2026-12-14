from fastrag.api.excerpt import focused_excerpt
from fastrag.api.http import answer_out
from fastrag.domain import Answer, Citation, Passage

FILLER = "Работникам предоставляются выходные дни по графику. " * 12
VACATION = (
    "Ежегодный основной оплачиваемый отпуск предоставляется продолжительностью 28 календарных дней."
)
EXTRA = "Работникам с ненормированным рабочим днём предоставляется дополнительный отпуск три дня."


def test_excerpt_starts_at_the_sentence_the_claim_rests_on() -> None:
    text = FILLER + VACATION + " Прочие условия. " + FILLER

    excerpt = focused_excerpt(text, ["Ежегодный отпуск составляет 28 календарных дней."], 300)

    assert excerpt.startswith(VACATION)
    assert len(excerpt) <= 300


def test_sentence_found_by_word_stems_not_exact_forms() -> None:
    text = FILLER + EXTRA

    claim = "Для работников с ненормированным рабочим днем положен отпуск."

    excerpt = focused_excerpt(text, [claim], 300)

    assert EXTRA in excerpt


def test_short_text_is_returned_whole() -> None:
    assert focused_excerpt(VACATION, ["отпуск 28 дней"], 300) == VACATION


def test_without_any_shared_words_the_excerpt_is_the_beginning() -> None:
    text = FILLER + VACATION

    assert focused_excerpt(text, ["Пароль меняют раз в квартал."], 120) == text[:120]


def test_match_at_the_end_still_opens_the_excerpt() -> None:
    text = FILLER + VACATION

    excerpt = focused_excerpt(text, ["отпуск 28 календарных дней"], 300)

    assert excerpt == VACATION


def test_answer_source_shows_the_cited_part_of_a_long_fragment() -> None:
    chunk = Passage("A-HR-005#3", "A-HR-005", "A-HR-005", "", FILLER + EXTRA, "local", 0.9)
    answer = Answer(
        "Отпуск 28 дней [S1]. При ненормированном рабочем дне добавляют три дня [S2].",
        (
            Citation("A-HR-005#0", "A-HR-005", "A-HR-005", "", "local"),
            Citation(chunk.chunk_id, "A-HR-005", "A-HR-005", "", "local"),
        ),
        False,
        None,
        {},
        (Passage("A-HR-005#0", "A-HR-005", "A-HR-005", "", VACATION, "local", 0.9), chunk),
        (chunk,),
    )

    sources = answer_out(answer).sources

    assert sources[0].excerpt == VACATION
    assert EXTRA in sources[1].excerpt
