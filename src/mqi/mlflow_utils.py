from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import mlflow


def setup_mlflow(tracking_uri: str, experiment_name: str) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_dict_as_json(d: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(__import__("json").dumps(d, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(path))
