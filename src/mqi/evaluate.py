from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score


@dataclass(frozen=True)
class Metrics:
    roc_auc: float
    mcc: float


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Metrics:
    y_pred = (y_prob >= threshold).astype(int)
    roc = float(roc_auc_score(y_true, y_prob))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    return Metrics(roc_auc=roc, mcc=mcc)


def metrics_dict(metrics: Metrics) -> Dict[str, float]:
    return {"roc_auc": metrics.roc_auc, "mcc": metrics.mcc}
