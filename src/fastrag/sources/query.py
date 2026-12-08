"""Turns a natural-language question into a keyword query for a full-text search.

Wikipedia's search requires every word to match, so a whole question finds
nothing. Question words and function words are dropped, and named terms
(Latin or digits, or a capitalised word inside a sentence) are placed first.
"""

import re

_TOKEN = re.compile(r"\w+(?:-\w+)*")
_LATIN_OR_DIGIT = re.compile(r"[A-Za-z0-9]")
_ACRONYM = re.compile(r"[A-Z]+")
_SENTENCE_END = ".!?;:\n"
_OPENING_PUNCTUATION = ' \t«"„“('

STOPWORDS = frozenset(
    {
        "а",
        "без",
        "был",
        "была",
        "были",
        "было",
        "быть",
        "в",
        "во",
        "вот",
        "все",
        "всё",
        "где",
        "да",
        "для",
        "до",
        "его",
        "ее",
        "ей",
        "ему",
        "есть",
        "ещё",
        "её",
        "же",
        "за",
        "зачем",
        "и",
        "из",
        "или",
        "им",
        "ими",
        "используется",
        "используются",
        "их",
        "к",
        "как",
        "какая",
        "какие",
        "каким",
        "какими",
        "каких",
        "какого",
        "какое",
        "какой",
        "каком",
        "какую",
        "кем",
        "когда",
        "кого",
        "кому",
        "которая",
        "которую",
        "которые",
        "который",
        "которых",
        "кто",
        "куда",
        "ли",
        "либо",
        "между",
        "меня",
        "мне",
        "много",
        "может",
        "можно",
        "на",
        "над",
        "нам",
        "нас",
        "не",
        "ней",
        "нем",
        "нет",
        "ни",
        "них",
        "нём",
        "о",
        "об",
        "обо",
        "он",
        "она",
        "они",
        "оно",
        "от",
        "откуда",
        "по",
        "под",
        "почему",
        "представляет",
        "представляют",
        "при",
        "про",
        "с",
        "своей",
        "свой",
        "сколько",
        "со",
        "собой",
        "та",
        "также",
        "те",
        "то",
        "того",
        "тоже",
        "тот",
        "у",
        "указан",
        "указана",
        "указано",
        "указаны",
        "чего",
        "чем",
        "чему",
        "через",
        "что",
        "чья",
        "эта",
        "эти",
        "этих",
        "это",
        "этого",
        "этой",
        "этом",
        "этот",
        "является",
        "являются",
    }
)


def keyword_query(question: str, max_terms: int = 6) -> str:
    return " ".join(_ranked_terms(question, max_terms)) or question.strip()


def search_expression(question: str, max_terms: int = 6) -> str:
    terms = _ranked_terms(question, max_terms)
    if not terms:
        return question.strip()
    return " OR ".join(terms)


def _ranked_terms(question: str, max_terms: int) -> list[str]:
    terms = _terms(question)
    named = [word for word, is_named in terms if is_named]
    rest = [word for word, is_named in terms if not is_named]
    return (named + rest)[:max_terms]


def _terms(question: str) -> list[tuple[str, bool]]:
    found: dict[str, tuple[str, bool]] = {}
    for match in _TOKEN.finditer(question):
        word = match.group()
        key = word.lower()
        if key in STOPWORDS or not _worth_keeping(word):
            continue
        first_spelling, was_named = found.get(key, (word, False))
        found[key] = (first_spelling, was_named or _is_named(question, match.start(), word))
    return list(found.values())


def _worth_keeping(word: str) -> bool:
    return len(word) >= 3 or any(c.isdigit() for c in word) or _ACRONYM.fullmatch(word) is not None


def _is_named(question: str, start: int, word: str) -> bool:
    if _LATIN_OR_DIGIT.search(word):
        return True
    if not word[0].isupper():
        return False
    before = question[:start].rstrip(_OPENING_PUNCTUATION)
    sentence_start = not before or before[-1] in _SENTENCE_END
    return not sentence_start
