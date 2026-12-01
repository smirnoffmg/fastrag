import math

from fastrag.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k_counts_relevant_found_in_top_k() -> None:
    assert recall_at_k(["a", "x", "b"], {"a", "b", "c"}, k=2) == 1 / 3


def test_reciprocal_rank_of_first_relevant() -> None:
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == 1 / 3
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_ndcg_is_one_for_ideal_order_and_lower_otherwise() -> None:
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=3) == 1.0
    worse = ndcg_at_k(["x", "a", "b"], {"a", "b"}, k=3)
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert math.isclose(worse, expected)


def test_metrics_with_no_relevant_documents_are_zero() -> None:
    assert recall_at_k(["a"], set(), k=1) == 0.0
    assert ndcg_at_k(["a"], set(), k=1) == 0.0
