"""Settings split by the freeze rule.

Everything that changes behaviour (models, prompt sizes, thresholds) is read from
config.toml, which is committed and frozen with the code. The environment carries
what the check contract names: paths, the port, the LLM endpoint, key and model,
and the external source switch, address and timeout. Swapping Dataset A for
Dataset B cannot change how the system decides.
"""

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

# Wikimedia answers automated clients without a contact with HTTP 403, and the
# check contract gives the stand no variable to set one.
DEFAULT_USER_AGENT = "fastrag/0.1 (https://github.com/smirnoffmg/fastrag)"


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
    embedder_timeout_s: float
    reranker: str
    reranker_revision: str
    batch_size: int
    llm: str
    llm_timeout_s: float


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    context_chars: int
    deadline_s: float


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
    models_dir: Path | None
    port: int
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
    "batch_size": 1,
}
_POSITIVE = {"timeout_s", "deadline_s", "embedder_timeout_s", "llm_timeout_s"}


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


_TRUE = frozenset({"true", "1", "yes", "on"})
_FALSE = frozenset({"false", "0", "no", "off"})


def _flag(env: Mapping[str, str], name: str) -> bool | None:
    if name not in env:
        return None
    value = env[name].strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ConfigError(f"{name}: expected true or false, got {env[name]!r}")


def _seconds(env: Mapping[str, str], name: str) -> float | None:
    if name not in env:
        return None
    try:
        value = float(env[name])
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name}: expected a number of seconds above 0, got {env[name]!r}")
    return value


def _fitted(s: ExternalSourceSettings, deadline_s: float) -> ExternalSourceSettings:
    """A source that cannot finish its attempts before the deadline loses its
    retries and gets a timeout with a margin, so the deadline is what ends it."""
    if _worst_case_s(s) < deadline_s:
        return s
    return replace(s, retries=0, timeout_s=min(s.timeout_s, 0.8 * deadline_s))


def _external(raw: Mapping[str, Any], env: Mapping[str, str]) -> ExternalSettings:
    if "external" not in raw:
        raise ConfigError("config.toml: missing section [external]")
    section = dict(raw["external"])
    sources = tuple(
        _build(ExternalSourceSettings, "external.sources", s) for s in section.pop("sources", [])
    )
    external = _build(ExternalSettings, "external", {**section, "sources": sources})
    enabled = _flag(env, "EXTERNAL_ENABLED")
    deadline_s = _seconds(env, "EXTERNAL_TIMEOUT_SEC")
    base_url = env.get("EXTERNAL_BASE_URL")
    if deadline_s is not None:
        sources = tuple(_fitted(s, deadline_s) for s in sources)
    if base_url:
        sources = tuple(replace(s, base_url=base_url) for s in sources)
    external = replace(
        external,
        enabled=external.enabled if enabled is None else enabled,
        deadline_s=external.deadline_s if deadline_s is None else deadline_s,
        sources=sources,
    )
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


def _port(env: Mapping[str, str]) -> int:
    text = env.get("PORT", "8000")
    if not text.isdecimal() or not 1 <= int(text) <= 65535:
        raise ConfigError(f"PORT: expected 1..65535, got {text!r}")
    return int(text)


def _optional_path(env: Mapping[str, str], name: str) -> Path | None:
    return Path(env[name]) if env.get(name) else None


def load_settings(toml_text: str, env: Mapping[str, str]) -> Settings:
    raw = tomllib.loads(toml_text)
    models = _section(raw, "models", ModelSettings)
    if env.get("LLM_MODEL"):
        models = replace(models, llm=env["LLM_MODEL"])
    return Settings(
        chunking=_section(raw, "chunking", ChunkingSettings),
        retrieval=_section(raw, "retrieval", RetrievalSettings),
        gate=_section(raw, "gate", GateSettings),
        models=models,
        generation=_section(raw, "generation", GenerationSettings),
        external=_external(raw, env),
        dataset_path=_optional_path(env, "DATA_DIR"),
        index_dir=Path(env.get("INDEX_DIR", "index")),
        cache_dir=Path(env.get("CACHE_DIR", "cache")),
        models_dir=_optional_path(env, "MODELS_DIR"),
        port=_port(env),
        llm_base_url=env.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=env.get("LLM_API_KEY"),
        mlflow_tracking_uri=env.get("MLFLOW_TRACKING_URI"),
        external_user_agent=env.get("EXTERNAL_USER_AGENT", DEFAULT_USER_AGENT),
    )


def read_settings(path: Path, env: Mapping[str, str]) -> Settings:
    return load_settings(path.read_text(encoding="utf-8"), env)
