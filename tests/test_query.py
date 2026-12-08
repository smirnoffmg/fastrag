from fastrag.sources.query import keyword_query, search_expression

OPENVPN_QUESTION = (
    "Для удалённого доступа используется OpenVPN. Что представляет собой технология OpenVPN, "
    "по какой лицензии она распространяется и какую криптографическую библиотеку использует?"
)
LAW_QUESTION = (
    "Регламент работы с обращениями по ПДн ссылается на Федеральный закон № 152-ФЗ "
    "«О персональных данных». Когда был принят этот закон и с какой даты он вступил в силу?"
)
PHONER_QUESTION = (
    "В инструкции по настройке PhonerLite указан предпочтительный транспортный протокол TCP. "
    "Как расшифровывается TCP и чем он принципиально отличается от UDP?"
)


def test_named_terms_come_first_and_question_words_are_dropped() -> None:
    result = keyword_query(OPENVPN_QUESTION).split()
    assert result[0] == "OpenVPN"
    assert "лицензии" in result
    for dropped in ("Что", "по", "какую", "собой"):
        assert dropped not in result


def test_law_number_is_kept_whole_and_length_is_capped() -> None:
    result = keyword_query(LAW_QUESTION).split()
    assert "152-ФЗ" in result
    assert len(result) <= 6


def test_acronyms_are_kept_once_and_names_survive() -> None:
    result = keyword_query(PHONER_QUESTION).split()
    assert result.count("TCP") == 1
    assert result.count("UDP") == 1
    assert "PhonerLite" in result


def test_question_without_content_words_is_returned_unchanged() -> None:
    assert keyword_query("что это?") == "что это?"


def test_dedupe_is_case_insensitive_and_keeps_first_spelling() -> None:
    assert keyword_query("tcp TCP tcp") == "tcp"


def test_max_terms_is_respected() -> None:
    assert len(keyword_query(OPENVPN_QUESTION, max_terms=2).split()) == 2


def test_search_expression_joins_keywords_with_or() -> None:
    result = search_expression(OPENVPN_QUESTION)
    assert result.startswith("OpenVPN OR ")
    assert " OR " in result
    assert "Что" not in result.split()


def test_single_keyword_is_sent_without_or() -> None:
    assert search_expression("регламент") == "регламент"


def test_question_without_content_words_is_sent_unchanged() -> None:
    assert search_expression("что это?") == "что это?"
