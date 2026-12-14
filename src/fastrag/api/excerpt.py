"""The part of a fragment that an answer sentence rests on.

A fragment runs up to max_chars of the chunking settings, and the fact a
sentence cites is often past the first few hundred characters; an excerpt cut
from the start then shows the reader nothing of what was cited.
"""

import re
from collections.abc import Sequence

_SENTENCE = re.compile(r"[^.!?…]+(?:[.!?…]+|$)\s*")
_WORD = re.compile(r"\w+")
# Russian inflects endings; five leading letters keep «рабочим» and «рабочий» together.
_STEM = 5


def _stems(text: str) -> set[str]:
    return {
        w[:_STEM]
        for w in _WORD.findall(text.lower().replace("ё", "е"))
        if len(w) >= 4 or w.isdigit()
    }


def focused_excerpt(text: str, claims: Sequence[str], width: int) -> str:
    if len(text) <= width:
        return text
    wanted = _stems(" ".join(claims))
    spans = [m.span() for m in _SENTENCE.finditer(text)]
    scores = [len(_stems(text[a:b]) & wanted) for a, b in spans]
    if not spans or max(scores) == 0:
        return text[:width]
    best = scores.index(max(scores))
    start, end = spans[best]
    for _, b in spans[best + 1 :]:
        if b - start > width:
            break
        end = b
    return text[start : min(end, start + width)].strip()
