from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.append(str(_Path(__file__).resolve().parents[1]))


import argparse
from pathlib import Path

from mqi.config import load_config
from mqi.training import train_end_to_end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    args = ap.parse_args()

    cfg = load_config(args.config).raw

    paths = cfg["paths"]
    dataset = cfg["dataset"]
    project = cfg["project"]

    artifacts_dir = Path(paths["artifacts_dir"])
    models_dir = Path(paths["models_dir"])

    result = train_end_to_end(
        date_csv=Path(dataset["date_csv"]),
        numeric_csv=Path(dataset["numeric_csv"]),
        artifacts_dir=artifacts_dir,
        models_dir=models_dir,
        mlflow_tracking_uri=str(paths["mlflow_tracking_uri"]),
        experiment_name=str(project["name"]),
        run_name=str(project.get("run_name", "run")),
        training_cfg=cfg["training"],
        model_cfg=cfg["model"],
    )

    print("\nTraining complete")
    print(f"Model version: {result.model_version}")
    print(f"Threshold: {result.threshold:.4f}")
    print(f"Metrics: {result.metrics}")
    print(f"Model dir: {result.model_dir}")


if __name__ == "__main__":
    main()
