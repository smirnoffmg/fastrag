from fastrag.evaluation.run import DevItem, doc_ranking, refusal_scores, retrieval_scores


def test_chunk_ranking_becomes_document_ranking_keeping_first_position() -> None:
    assert doc_ranking(["a.md#3", "b.md#0", "a.md#1", "c.md#2"]) == ["a.md", "b.md", "c.md"]


def test_retrieval_scores_average_over_answerable_questions_only() -> None:
    items = [
        DevItem("1", "q1", frozenset({"a.md"}), True),
        DevItem("2", "q2", frozenset({"b.md"}), True),
        DevItem("3", "q3", frozenset(), False),
    ]
    rankings = {"1": ["a.md", "x.md"], "2": ["x.md", "b.md"], "3": ["a.md"]}
    s = retrieval_scores(items, rankings, k=5)
    assert s == {"recall@5": 1.0, "mrr": 0.75, "ndcg@5": (1 + 1 / 1.584962500721156) / 2}


def test_refusal_scores_treat_refusal_as_the_positive_class() -> None:
    items = [
        DevItem("1", "q", frozenset({"a"}), True),
        DevItem("2", "q", frozenset(), False),
        DevItem("3", "q", frozenset(), False),
    ]
    refused = {"1": True, "2": True, "3": False}
    assert refusal_scores(items, refused) == {"refusal_precision": 0.5, "refusal_recall": 0.5}
