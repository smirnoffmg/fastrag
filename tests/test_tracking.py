from fastrag.config import load_settings
from fastrag.evaluation.tracking import metric_names, run_params
from tests.test_config import TOML


def test_metric_names_follow_mlflow_rules() -> None:
    table = {"bm25 (baseline)": {"recall@5": 0.5, "mrr": 0.4}, "hybrid + rerank": {"ndcg@5": 0.7}}
    assert metric_names(table) == {
        "bm25/recall_at_5": 0.5,
        "bm25/mrr": 0.4,
        "hybrid_rerank/ndcg_at_5": 0.7,
    }


def test_run_params_carry_frozen_config_and_never_the_key() -> None:
    settings = load_settings(TOML, {"DATA_DIR": "/data/a", "LLM_API_KEY": "secret"})
    params = run_params(settings, index_version="v1")
    assert params["retrieval.rrf_k"] == "60"
    assert params["gate.threshold"] == "0.3"
    assert params["models.reranker"] == "BAAI/bge-reranker-v2-m3"
    assert params["dataset_path"] == "/data/a"
    assert params["index_version"] == "v1"
    assert "secret" not in params.values()


def test_run_params_leave_out_endpoints() -> None:
    params = run_params(load_settings(TOML, {}), index_version="v1")
    assert not any("wikipedia.org" in v or "example.org" in v for v in params.values())
    assert params["external.sources.wikipedia.limit"] == "3"
