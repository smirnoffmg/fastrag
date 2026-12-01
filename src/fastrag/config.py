"""Settings split by the freeze rule.

Everything that changes behaviour (models, prompt sizes, thresholds) is read from
config.toml, which is committed and frozen with the code. The environment may
carry only paths, endpoints and keys, so swapping Dataset A for Dataset B
cannot change how the system decides.
"""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ChunkingSettings:
    max_chars: int
    overlap_chars: int


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    lexical_k: int
    dense_k: int
    rrf_k: int
    rerank_candidates: int
    rerank_chars: int
    context_k: int


@dataclass(frozen=True, slots=True)
class GateSettings:
    threshold: float


@dataclass(frozen=True, slots=True)
class ModelSettings:
    embedder: str
    reranker: str
    llm: str


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    context_chars: int


@dataclass(frozen=True, slots=True)
class ExternalSourceSettings:
    name: str
    kind: str
    base_url: str
    timeout_s: float
    retries: int
    backoff_s: float
    breaker_failures: int
    breaker_reset_s: float
    limit: int


@dataclass(frozen=True, slots=True)
class ExternalSettings:
    enabled: bool
    deadline_s: float
    sources: tuple[ExternalSourceSettings, ...]


@dataclass(frozen=True, slots=True)
class Settings:
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    gate: GateSettings
    models: ModelSettings
    generation: GenerationSettings
    external: ExternalSettings
    dataset_path: Path | None
    index_dir: Path
    cache_dir: Path
    embedder_url: str
    reranker_url: str
    llm_base_url: str
    llm_api_key: str | None
    mlflow_tracking_uri: str | None
    external_user_agent: str


def _section[T](raw: Mapping[str, Any], name: str, cls: type[T]) -> T:
    if name not in raw:
        raise ConfigError(f"config.toml: missing section [{name}]")
    try:
        return cls(**raw[name])
    except TypeError as e:
        raise ConfigError(f"config.toml [{name}]: {e}") from e


def _external(raw: Mapping[str, Any]) -> ExternalSettings:
    if "external" not in raw:
        raise ConfigError("config.toml: missing section [external]")
    section = dict(raw["external"])
    try:
        sources = tuple(ExternalSourceSettings(**s) for s in section.pop("sources", []))
        external = ExternalSettings(sources=sources, **section)
    except TypeError as e:
        raise ConfigError(f"config.toml [external]: {e}") from e
    names = [s.name for s in sources]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigError(f"config.toml [external]: duplicate source names {duplicates}")
    return external


def load_settings(toml_text: str, env: Mapping[str, str]) -> Settings:
    raw = tomllib.loads(toml_text)
    dataset = env.get("DATASET_PATH")
    return Settings(
        chunking=_section(raw, "chunking", ChunkingSettings),
        retrieval=_section(raw, "retrieval", RetrievalSettings),
        gate=_section(raw, "gate", GateSettings),
        models=_section(raw, "models", ModelSettings),
        generation=_section(raw, "generation", GenerationSettings),
        external=_external(raw),
        dataset_path=Path(dataset) if dataset else None,
        index_dir=Path(env.get("INDEX_DIR", "index")),
        cache_dir=Path(env.get("CACHE_DIR", "cache")),
        embedder_url=env.get("EMBEDDER_URL", "http://localhost:11434"),
        reranker_url=env.get("RERANKER_URL", "http://localhost:8012"),
        llm_base_url=env.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=env.get("LLM_API_KEY"),
        mlflow_tracking_uri=env.get("MLFLOW_TRACKING_URI"),
        external_user_agent=env.get("EXTERNAL_USER_AGENT", "fastrag-prototype/0.1"),
    )


def read_settings(path: Path, env: Mapping[str, str]) -> Settings:
    return load_settings(path.read_text(encoding="utf-8"), env)
