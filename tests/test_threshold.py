import numpy as np
from mqi.threshold import find_best_threshold_for_mcc

def test_threshold_search_runs():
    y_true = np.array([0,0,0,1,1,1])
    y_prob = np.array([0.1,0.2,0.4,0.6,0.8,0.9])
    res = find_best_threshold_for_mcc(y_true, y_prob)
    assert 0.0 < res.threshold < 1.0
