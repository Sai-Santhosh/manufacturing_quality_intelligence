from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
from sklearn.metrics import matthews_corrcoef


@dataclass(frozen=True)
class ThresholdSearchResult:
    threshold: float
    best_mcc: float


def find_best_threshold_for_mcc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Iterable[float] | None = None,
) -> ThresholdSearchResult:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 181)  # step ~0.005

    best_t = 0.5
    best_mcc = -1.0
    y_true = y_true.astype(int)

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        mcc = matthews_corrcoef(y_true, y_pred)
        if mcc > best_mcc:
            best_mcc = float(mcc)
            best_t = float(t)

    return ThresholdSearchResult(threshold=best_t, best_mcc=best_mcc)
