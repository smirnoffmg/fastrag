from collections.abc import Mapping
from typing import Any

import mlflow


class MlflowTracker:
    def __init__(self, tracking_uri: str, experiment: str) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def log_run(
        self,
        name: str,
        params: Mapping[str, str],
        metrics: Mapping[str, float],
        artifacts: Mapping[str, Any],
    ) -> str:
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(dict(params))
            mlflow.log_metrics(dict(metrics))
            for filename, payload in artifacts.items():
                if isinstance(payload, str):
                    mlflow.log_text(payload, filename)
                else:
                    mlflow.log_dict(payload, filename)
            return str(run.info.run_id)
