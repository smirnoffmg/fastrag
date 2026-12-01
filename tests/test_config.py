from pathlib import Path

import pytest

from fastrag.config import ConfigError, load_settings

TOML = """
[chunking]
max_chars = 1600
overlap_chars = 200

[retrieval]
lexical_k = 50
dense_k = 50
rrf_k = 60
rerank_candidates = 20
rerank_chars = 1500
context_k = 5

[gate]
threshold = 0.3

[models]
embedder = "bge-m3"
reranker = "bge-reranker-v2-m3"
llm = "some-llm"
embedder_timeout_s = 30.0
reranker_timeout_s = 30.0
llm_timeout_s = 120.0

[generation]
context_chars = 8000

[external]
enabled = true
deadline_s = 6.0

[[external.sources]]
name = "wikipedia"
kind = "mediawiki"
base_url = "https://ru.wikipedia.org/w/api.php"
timeout_s = 1.0
retries = 2
backoff_s = 0.5
breaker_failures = 3
breaker_reset_s = 30.0
limit = 3

[[external.sources]]
name = "ruwiki"
kind = "mediawiki"
base_url = "https://example.org/w/api.php"
timeout_s = 3.0
retries = 0
backoff_s = 0.5
breaker_failures = 3
breaker_reset_s = 30.0
limit = 3
"""


def test_frozen_values_come_from_toml_and_paths_from_env() -> None:
    s = load_settings(TOML, {"DATASET_PATH": "/data/b", "LLM_API_KEY": "k"})
    assert s.dataset_path == Path("/data/b")
    assert s.gate.threshold == 0.3
    assert s.retrieval.rrf_k == 60
    assert s.llm_api_key == "k"
    assert s.index_dir == Path("index")


def test_env_cannot_override_frozen_values() -> None:
    s = load_settings(TOML, {"GATE_THRESHOLD": "0.9"})
    assert s.gate.threshold == 0.3


def test_missing_section_is_reported_by_name() -> None:
    with pytest.raises(ConfigError, match="gate"):
        load_settings(TOML.replace("[gate]\nthreshold = 0.3\n", ""), {})


def test_external_sources_are_a_list_in_config_order() -> None:
    s = load_settings(TOML, {})
    assert [src.name for src in s.external.sources] == ["wikipedia", "ruwiki"]
    assert s.external.sources[1].retries == 0
    assert s.external.deadline_s == 6.0


def test_duplicate_source_names_are_rejected() -> None:
    with pytest.raises(ConfigError, match="ruwiki"):
        load_settings(TOML.replace('name = "wikipedia"', 'name = "ruwiki"'), {})


def test_user_agent_with_contact_comes_from_env() -> None:
    s = load_settings(TOML, {"EXTERNAL_USER_AGENT": "team/1.0 (ops@example.org)"})
    assert s.external_user_agent == "team/1.0 (ops@example.org)"


def test_model_timeouts_are_frozen_config() -> None:
    s = load_settings(TOML, {})
    assert (s.models.embedder_timeout_s, s.models.llm_timeout_s) == (30.0, 120.0)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("threshold = 0.3", 'threshold = "0.3"', r"\[gate\] threshold"),
        ("threshold = 0.3", "threshold = nan", r"\[gate\] threshold"),
        ("context_k = 5", "context_k = 0", r"\[retrieval\] context_k"),
        ("context_k = 5", "context_k = true", r"\[retrieval\] context_k"),
        ("overlap_chars = 200", "overlap_chars = -1", r"\[chunking\] overlap_chars"),
        ("deadline_s = 6.0", "deadline_s = -1.0", r"\[external\] deadline_s"),
        ("enabled = true", "enabled = 1", r"\[external\] enabled"),
        ('llm = "some-llm"', "llm = 7", r"\[models\] llm"),
        ("limit = 3", "limit = 0", r"\[external.sources\] limit"),
        ("retries = 0", "retries = -1", r"\[external.sources\] retries"),
    ],
)
def test_wrong_type_or_range_fails_at_load(old: str, new: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings(TOML.replace(old, new, 1), {})


def test_integer_where_a_float_is_expected_is_accepted() -> None:
    s = load_settings(TOML.replace("threshold = 0.3", "threshold = 0"), {})
    assert s.gate.threshold == 0.0


def test_source_whose_retries_cannot_finish_before_the_deadline_is_rejected() -> None:
    # 1.0 * 3 attempts + 0.5 + 1.0 backoff = 4.5 s against a 4.0 s deadline.
    with pytest.raises(ConfigError, match="wikipedia.*4.5.*4.0"):
        load_settings(TOML.replace("deadline_s = 6.0", "deadline_s = 4.0"), {})
