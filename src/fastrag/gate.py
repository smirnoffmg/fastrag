from collections.abc import Sequence

from fastrag.domain import Passage


def has_evidence(passages: Sequence[Passage], threshold: float) -> bool:
    """True when the best passage, local or external, clears the frozen
    reranker-score threshold."""
    return bool(passages) and passages[0].score >= threshold
