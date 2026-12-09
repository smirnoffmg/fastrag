"""Turns a natural-language question into a keyword query for a full-text search.

Wikipedia's search requires every word to match, so a whole question finds
nothing. Words from a general stop list are dropped, and named terms (Latin or
digits, or a capitalised word inside a sentence) are placed first.
"""

import re
from importlib.resources import files

_TOKEN = re.compile(r"\w+(?:-\w+)*")
_LATIN_OR_DIGIT = re.compile(r"[A-Za-z0-9]")
_ACRONYM = re.compile(r"[A-Z]+")
_SENTENCE_END = ".!?;:\n"
_OPENING_PUNCTUATION = ' \t«"„“('


def _read_stopwords() -> frozenset[str]:
    """The Snowball Russian stop list, kept verbatim in stopwords_ru.txt
    (https://snowballstem.org/algorithms/russian/stop.txt): a word starts a line,
    a comment follows a vertical bar."""
    text = (files("fastrag.sources") / "stopwords_ru.txt").read_text(encoding="utf-8")
    return frozenset(
        line.split("|")[0].split()[0]
        for line in text.splitlines()
        if line[:1] not in ("", " ", "|")
    )


STOPWORDS = _read_stopwords()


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
        if key.replace("ё", "е") in STOPWORDS or not _worth_keeping(word):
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
