from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .evaluate import compute_metrics, metrics_dict
from .feature_selection import select_features_by_xgb_importance
from .io import BoschPaths, read_columns, split_selected_features, stream_sample_for_feature_selection, load_selected_matrix
from .mlflow_utils import setup_mlflow
from .registry import save_model_artifacts
from .threshold import find_best_threshold_for_mcc


@dataclass(frozen=True)
class TrainResult:
    model_version: str
    threshold: float
    metrics: Dict[str, float]
    selected_features: List[str]
    model_dir: Path


def _build_model(params: Dict[str, Any], random_state: int) -> XGBClassifier:
    # Keep params explicit and safe; override random_state and n_jobs.
    p = dict(params)
    p.setdefault("tree_method", "hist")
    p.setdefault("eval_metric", "auc")
    p["random_state"] = random_state
    p["n_jobs"] = max(1, int(p.get("n_jobs", 4)))
    return XGBClassifier(**p)


def train_end_to_end(
    date_csv: Path,
    numeric_csv: Path,
    artifacts_dir: Path,
    models_dir: Path,
    mlflow_tracking_uri: str,
    experiment_name: str,
    run_name: str,
    training_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
) -> TrainResult:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    chunksize = int(training_cfg["chunksize"])
    sample_frac = float(training_cfg["sample_frac_for_fs"])
    importance_threshold = float(training_cfg["importance_threshold"])
    cv_folds = int(training_cfg["cv_folds"])
    random_state = int(training_cfg.get("random_state", 42))

    setup_mlflow(mlflow_tracking_uri, experiment_name)

    with mlflow.start_run(run_name=run_name):
        # 1) Feature selection on a sampled set
        paths = BoschPaths(date_csv=date_csv, numeric_csv=numeric_csv)
        X_sample, y_sample = stream_sample_for_feature_selection(
            paths=paths,
            chunksize=chunksize,
            sample_frac=sample_frac,
            random_state=random_state,
        )

        fs = select_features_by_xgb_importance(
            X=X_sample,
            y=y_sample,
            importance_threshold=importance_threshold,
            random_state=random_state,
        )
        selected_features = fs.selected_features

        # Persist feature importance map for inspection
        imp_path = artifacts_dir / "feature_importances.json"
        imp_path.write_text(json.dumps(fs.importances, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(imp_path))

        # 2) Load full matrix for selected features
        date_cols = read_columns(date_csv)
        num_cols = read_columns(numeric_csv)
        date_features, numeric_features = split_selected_features(selected_features, date_cols, num_cols)

        # Sanity guard for tiny selections
        if len(date_features) + len(numeric_features) < 2:
            raise RuntimeError(
                "Feature selection returned too few features. Try lowering importance_threshold."
            )

        X, y = load_selected_matrix(paths, date_features, numeric_features)

        # 3) CV to get out-of-fold probabilities
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        oof = np.zeros(len(y), dtype=np.float32)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
            Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
            ytr, yva = y.iloc[tr_idx], y.iloc[va_idx]

            model = _build_model(model_cfg["params"], random_state + fold)
            model.fit(Xtr, ytr)

            oof[va_idx] = model.predict_proba(Xva)[:, 1].astype(np.float32)

        # 4) Threshold selection (optimize MCC)
        ts = find_best_threshold_for_mcc(y.to_numpy(), oof)
        threshold = ts.threshold

        metrics = metrics_dict(compute_metrics(y.to_numpy(), oof, threshold))
        mlflow.log_params({
            "chunksize": chunksize,
            "sample_frac_for_fs": sample_frac,
            "importance_threshold": importance_threshold,
            "cv_folds": cv_folds,
            "selected_feature_count": len(selected_features),
            "threshold": threshold,
        })
        mlflow.log_metrics(metrics)

        # 5) Train final model on all data
        final_model = _build_model(model_cfg["params"], random_state)
        final_model.fit(X, y)

        metadata = {
            "threshold": threshold,
            "metrics": metrics,
            "selected_features": selected_features,
            "date_feature_count": len(date_features),
            "numeric_feature_count": len(numeric_features),
        }

        artifact = save_model_artifacts(
            model=final_model,
            selected_features=["Id"] + date_features + numeric_features,  # stable order for serving
            metadata=metadata,
            models_dir=models_dir,
        )

        mlflow.log_artifacts(str(artifact.model_path.parent))

        return TrainResult(
            model_version=artifact.version,
            threshold=threshold,
            metrics=metrics,
            selected_features=["Id"] + date_features + numeric_features,
            model_dir=artifact.model_path.parent,
        )
