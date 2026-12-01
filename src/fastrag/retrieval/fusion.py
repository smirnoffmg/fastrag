"""Reciprocal rank fusion (Cormack et al., SIGIR 2009); k = 60 as in the paper.

The fused score is built from ranks only, so it carries no notion of relevance
and cannot serve as the refusal threshold.
"""

from collections.abc import Iterable, Sequence


def rrf(rankings: Iterable[Sequence[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))
