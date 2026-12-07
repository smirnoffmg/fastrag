import math
from typing import Any

import numpy as np
import pytest

from fastrag.adapters.local_models import LocalReranker
from fastrag.ports import ModelUnavailable


class FakeScorer:
    def __init__(self, scores: Any = None, fail: Exception | None = None) -> None:
        self.scores, self.fail = scores, fail
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]], **kw: Any) -> Any:
        self.pairs = pairs
        if self.fail:
            raise self.fail
        return self.scores if self.scores is not None else np.arange(len(pairs), dtype=float)


@pytest.mark.anyio
async def test_reranker_scores_every_text_against_the_query() -> None:
    model = FakeScorer(np.array([2.5, -1.0], dtype=np.float32))
    scores = await LocalReranker(model, batch_size=8).score("q", ["x", "y"])
    assert scores == [2.5, -1.0]
    assert model.pairs == [("q", "x"), ("q", "y")]


@pytest.mark.anyio
async def test_reranker_rejects_missing_or_non_finite_scores() -> None:
    with pytest.raises(ModelUnavailable):
        await LocalReranker(FakeScorer(np.array([1.0])), batch_size=8).score("q", ["x", "y"])
    with pytest.raises(ModelUnavailable):
        await LocalReranker(FakeScorer(np.array([math.nan])), batch_size=8).score("q", ["x"])
    with pytest.raises(ModelUnavailable):
        await LocalReranker(FakeScorer(fail=ValueError("x")), batch_size=8).score("q", ["x"])


@pytest.mark.anyio
async def test_empty_input_does_not_call_the_model() -> None:
    model = FakeScorer()
    assert await LocalReranker(model, batch_size=8).score("q", []) == []
    assert model.pairs == []
