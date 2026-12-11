"""Rolling-origin folds and error metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import regression_metrics, rolling_origin_folds


def test_rolling_folds_expand_the_training_window():
    folds = rolling_origin_folds(n_obs=12, min_train=6, horizon=3, step=1)
    assert folds[0][0] == 6
    assert all(folds[i + 1][0] == folds[i][0] + 1 for i in range(len(folds) - 1))
    assert all(end - start == 3 for start, end in folds)
    assert folds[-1][1] <= 12


def test_metrics_match_hand_calculation():
    actual = np.array([100.0, 200.0, 0.0])
    predicted = np.array([110.0, 180.0, 5.0])
    scores = regression_metrics(actual, predicted)
    assert scores["MAE"] == pytest.approx((10 + 20 + 5) / 3)
    assert scores["WAPE"] == pytest.approx(35 / 300 * 100)
    # MAPE only uses months with nonzero actuals.
    assert scores["MAPE"] == pytest.approx((10 / 100 + 20 / 200) / 2 * 100)
