from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


@dataclass(frozen=True)
class FeatureSelectionResult:
    selected_features: List[str]
    importances: Dict[str, float]


def select_features_by_xgb_importance(
    X: pd.DataFrame,
    y: pd.Series,
    importance_threshold: float,
    random_state: int,
    n_estimators: int = 200,
    max_depth: int = 3,
    learning_rate: float = 0.05,
) -> FeatureSelectionResult:
    """Train a lightweight XGBoost model and select features above a threshold."""
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.9,
        colsample_bytree=0.6,
        reg_lambda=1.0,
        min_child_weight=1.0,
        tree_method="hist",
        eval_metric="auc",
        random_state=random_state,
        n_jobs=4,
    )
    model.fit(X, y)

    importances = model.feature_importances_
    imp_map = {c: float(v) for c, v in zip(X.columns, importances)}

    selected = [c for c, v in imp_map.items() if v >= importance_threshold]
    selected = sorted(selected, key=lambda c: imp_map[c], reverse=True)

    return FeatureSelectionResult(selected_features=selected, importances=imp_map)
