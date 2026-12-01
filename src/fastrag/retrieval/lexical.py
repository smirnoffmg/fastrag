"""Okapi BM25 over chunks; also the baseline the case asks to compare against.

Scores depend on corpus statistics (idf), so they are never used as a threshold:
the same relevance gives different numbers on Dataset B.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

import snowballstemmer  # type: ignore[import-untyped]

from fastrag.domain import Chunk, Passage

_WORD = re.compile(r"\w+")
_CYRILLIC = re.compile(r"[а-яё]")
_RU = snowballstemmer.stemmer("russian")
_EN = snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercased words reduced to Snowball stems, so «отпуска» meets «отпуск»."""
    words = _WORD.findall(text.lower())
    return [(_RU if _CYRILLIC.search(w) else _EN).stemWord(w) for w in words]


class BM25:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.ids = [c.id for c in chunks]
        self.tfs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / len(chunks) if chunks else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - m + 0.5) / (m + 0.5)) for t, m in df.items()}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        terms = set(tokenize(query))
        scored: list[tuple[float, str]] = []
        for cid, tf, length in zip(self.ids, self.tfs, self.lengths, strict=True):
            relative = length / self.avg_len if self.avg_len else 0.0
            norm = self.k1 * (1 - self.b + self.b * relative)
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (norm + tf[t]) for t in terms if t in tf)
            if s > 0:
                scored.append((s, cid))
        scored.sort(key=lambda p: (-p[0], p[1]))
        return [(cid, s) for s, cid in scored[:k]]


class LexicalSource:
    """BM25 alone behind the Source port: the retrieval half of the baseline system."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = BM25(chunks)

    async def search(self, query: str, k: int) -> list[Passage]:
        return [
            Passage(c.id, c.doc_id, c.title, c.locator, c.text, "local", score)
            for cid, score in self.bm25.search(query, k)
            for c in [self.by_id[cid]]
        ]
