"""Settings split by the freeze rule.

Everything that changes behaviour (models, prompt sizes, thresholds) is read from
config.toml, which is committed and frozen with the code. The environment may
carry only paths, endpoints and keys, so swapping Dataset A for Dataset B
cannot change how the system decides.
"""

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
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
    embedder_timeout_s: float
    reranker_timeout_s: float
    llm_timeout_s: float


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


_AT_LEAST = {
    "max_chars": 1,
    "overlap_chars": 0,
    "lexical_k": 1,
    "dense_k": 1,
    "rrf_k": 1,
    "rerank_candidates": 1,
    "rerank_chars": 1,
    "context_k": 1,
    "context_chars": 1,
    "retries": 0,
    "backoff_s": 0,
    "breaker_failures": 1,
    "breaker_reset_s": 0,
    "limit": 1,
}
_POSITIVE = {"timeout_s", "deadline_s", "embedder_timeout_s", "reranker_timeout_s", "llm_timeout_s"}


def _checked(where: str, name: str, kind: object, value: Any) -> Any:
    if kind not in (bool, int, float, str):
        return value
    # bool is an int in Python, but `true` where a number belongs is a typo.
    numeric = isinstance(value, int | float) and not isinstance(value, bool)
    ok = {
        bool: isinstance(value, bool),
        int: numeric and isinstance(value, int),
        float: numeric and math.isfinite(value),
        str: isinstance(value, str),
    }[kind]
    if not ok:
        name_of = getattr(kind, "__name__", str(kind))
        raise ConfigError(f"config.toml [{where}] {name}: expected {name_of}, got {value!r}")
    if name in _AT_LEAST and value < _AT_LEAST[name]:
        raise ConfigError(
            f"config.toml [{where}] {name}: must be >= {_AT_LEAST[name]}, got {value}"
        )
    if name in _POSITIVE and value <= 0:
        raise ConfigError(f"config.toml [{where}] {name}: must be > 0, got {value}")
    return float(value) if kind is float else value


def _build[T](cls: type[T], where: str, values: Mapping[str, Any]) -> T:
    try:
        obj = cls(**values)
    except TypeError as e:
        raise ConfigError(f"config.toml [{where}]: {e}") from e
    return cls(
        **{f.name: _checked(where, f.name, f.type, getattr(obj, f.name)) for f in fields(obj)}  # type: ignore[arg-type]
    )


def _section[T](raw: Mapping[str, Any], name: str, cls: type[T]) -> T:
    if name not in raw:
        raise ConfigError(f"config.toml: missing section [{name}]")
    return _build(cls, name, raw[name])


def _worst_case_s(s: ExternalSourceSettings) -> float:
    """Every attempt timing out, plus the backoff that doubles between attempts."""
    return s.timeout_s * (s.retries + 1) + s.backoff_s * (2.0**s.retries - 1)


def _external(raw: Mapping[str, Any]) -> ExternalSettings:
    if "external" not in raw:
        raise ConfigError("config.toml: missing section [external]")
    section = dict(raw["external"])
    sources = tuple(
        _build(ExternalSourceSettings, "external.sources", s) for s in section.pop("sources", [])
    )
    external = _build(ExternalSettings, "external", {**section, "sources": sources})
    names = [s.name for s in sources]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ConfigError(f"config.toml [external]: duplicate source names {duplicates}")
    # A source cancelled by the deadline mid-retry never reports its own failure
    # reason; its retries must be able to finish first.
    for s in sources if external.enabled else ():
        if _worst_case_s(s) >= external.deadline_s:
            raise ConfigError(
                f"config.toml [external.sources] {s.name}: attempts and backoff take up to"
                f" {_worst_case_s(s):.1f} s, not under deadline_s = {external.deadline_s:.1f}"
            )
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
