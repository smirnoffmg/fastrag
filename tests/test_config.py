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

[generation]
context_chars = 8000

[external]
enabled = true
deadline_s = 4.0

[[external.sources]]
name = "wikipedia"
kind = "mediawiki"
base_url = "https://ru.wikipedia.org/w/api.php"
timeout_s = 3.0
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
    assert s.external.deadline_s == 4.0


def test_duplicate_source_names_are_rejected() -> None:
    with pytest.raises(ConfigError, match="ruwiki"):
        load_settings(TOML.replace('name = "wikipedia"', 'name = "ruwiki"'), {})


def test_user_agent_with_contact_comes_from_env() -> None:
    s = load_settings(TOML, {"EXTERNAL_USER_AGENT": "team/1.0 (ops@example.org)"})
    assert s.external_user_agent == "team/1.0 (ops@example.org)"
