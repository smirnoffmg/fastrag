"""What an evaluation run records in the experiment journal.

Params are the frozen config plus the dataset and index version, so two runs
can be told apart by what changed. Keys and endpoints (model URLs, source
base_url) are never logged.
"""

import re
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Protocol

from fastrag.config import Settings

FROZEN_SECTIONS = ("chunking", "retrieval", "gate", "models", "generation", "external")


class ExperimentTracker(Protocol):
    def log_run(
        self,
        name: str,
        params: Mapping[str, str],
        metrics: Mapping[str, float],
        artifacts: Mapping[str, Any],
    ) -> str: ...


def _slug(text: str) -> str:
    text = text.replace("@", "_at_")
    text = re.sub(r"\(.*?\)", "", text)
    return re.sub(r"[^\w]+", "_", text).strip("_")


def metric_names(table: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    return {
        f"{_slug(system)}/{_slug(metric)}": value
        for system, scores in table.items()
        for metric, value in scores.items()
    }


def run_params(settings: Settings, index_version: str) -> dict[str, str]:
    params = {
        f"{section}.{key}": str(value)
        for section in FROZEN_SECTIONS
        for key, value in asdict(getattr(settings, section)).items()
        if key != "sources"
    }
    for source in settings.external.sources:
        for key, value in asdict(source).items():
            if key not in ("name", "base_url"):
                params[f"external.sources.{source.name}.{key}"] = str(value)
    params["dataset_path"] = str(settings.dataset_path or "")
    params["index_version"] = index_version
    return params
