"""Forecasting models, fallback behaviour and the recommendation rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from src.expense_forecast import forecast_expenses
from src.forecasting import model_selector
from src.forecasting.arima_model import fit_arima
from src.forecasting.baseline_model import fit_naive
from src.forecasting.driver_model import fit_driver_forecast, forecast_headcount
from src.forecasting.holt_model import fit_holt
from src.forecasting.model_selector import fit_with_fallback, recommend_model
from src.utils import ModelFitError, safe_growth_pct

HISTORY_INDEX = pd.date_range("2025-10-01", periods=12, freq="MS")
FUTURE_INDEX = pd.date_range("2026-10-01", periods=12, freq="MS")


@pytest.fixture
def series() -> pd.Series:
    values = [100, 110, 120, 130, 125, 140, 150, 145, 160, 170, 165, 180]
    return pd.Series(values, index=HISTORY_INDEX, dtype=float)


@pytest.fixture
def drivers() -> pd.DataFrame:
    index = HISTORY_INDEX.append(FUTURE_INDEX)
    days = np.where(index.month == 1, 10.0, 20.0)
    return pd.DataFrame(
        {
            "headcount_offshore": 100.0,
            "headcount_onshore": 0.0,
            "utilization": 0.9,
            "available_days": days,
        },
        index=index,
    )


def test_driver_forecast_scales_with_planned_available_days(series, drivers):
    result = fit_driver_forecast(series, FUTURE_INDEX, drivers)
    days = drivers.loc[FUTURE_INDEX, "available_days"].to_numpy()
    ratio = result.mean.to_numpy() / days
    assert np.allclose(ratio, ratio[0])
    assert result.mean.loc["2027-01-01"] == pytest.approx(result.mean.loc["2026-10-01"] * 10.0 / 20.0)


def test_driver_forecast_falls_back_when_planned_days_are_missing(series, drivers):
    drivers.loc["2027-03-01", "available_days"] = np.nan
    result, message = fit_with_fallback("driver", series, FUTURE_INDEX, drivers)
    assert result.model_key == config.FALLBACK_MODEL_KEY
    assert message is not None


def test_driver_forecast_uses_planned_utilization_and_known_headcount(series, drivers):
    # Headcount rises 1 per month over training; a known 150 in the first forecast month resets the level.
    drivers.loc[HISTORY_INDEX, "headcount_offshore"] = np.arange(100.0, 112.0)
    drivers["planned_utilization"] = np.nan
    drivers["known_headcount"] = np.nan
    drivers.loc["2026-11-01", "planned_utilization"] = 0.45
    drivers.loc["2026-10-01", "known_headcount"] = 150.0

    headcount = forecast_headcount(drivers, HISTORY_INDEX[-1], FUTURE_INDEX)
    assert headcount.iloc[0] == pytest.approx(150.0)
    assert headcount.iloc[2] == pytest.approx(152.0)

    result = fit_driver_forecast(series, FUTURE_INDEX, drivers)
    unplanned = result.mean.loc["2026-12-01"] / headcount.loc["2026-12-01"]
    planned = result.mean.loc["2026-11-01"] / headcount.loc["2026-11-01"]
    assert planned == pytest.approx(unplanned * 0.45 / 0.9)


def test_expense_forecast_scales_salary_with_headcount(drivers):
    drivers["known_headcount"] = np.nan
    expenses = pd.DataFrame(
        {"salaries": 100.0 * 1_000.0, "total_expenses": 100.0 * 1_000.0 + 500.0}, index=HISTORY_INDEX
    )
    drivers.loc["2026-10-01", "known_headcount"] = 120.0
    revenue = pd.Series(200_000.0, index=FUTURE_INDEX)
    table = forecast_expenses(expenses, drivers, revenue, HISTORY_INDEX[-1]).set_index("month")
    assert table.loc["2026-10-01", "total_expenses"] == pytest.approx(120 * 1_000.0 + 500.0)
    assert table.loc["2026-11-01", "total_expenses"] == pytest.approx(120 * 1_000.0 + 500.0)
    assert table.loc["2026-10-01", "contribution"] == pytest.approx(200_000.0 - 120_500.0)


def test_holt_returns_twelve_month_forecast_with_intervals(series):
    result = fit_holt(series, FUTURE_INDEX, damped=False)
    assert len(result.mean) == 12
    assert result.mean.index.equals(FUTURE_INDEX)
    assert set(result.intervals) == {0.8, 0.95}


def test_arima_returns_forecast_for_trending_series(series):
    result = fit_arima(series, FUTURE_INDEX)
    assert len(result.mean) == 12
    assert np.isfinite(result.mean.to_numpy()).all()


def test_fallback_uses_naive_when_model_fails(series, monkeypatch):
    original = model_selector.fit_and_forecast

    def failing(model_key, y, future_index, drivers=None):
        if model_key == "arima":
            raise ModelFitError("forced failure")
        return original(model_key, y, future_index, drivers)

    monkeypatch.setattr(model_selector, "fit_and_forecast", failing)
    result, message = fit_with_fallback("arima", series, FUTURE_INDEX)
    assert result.model_key == config.FALLBACK_MODEL_KEY
    assert message is not None and "naive" in message.lower()


def test_naive_forecast_repeats_last_value(series):
    result = fit_naive(series, FUTURE_INDEX)
    assert (result.mean == series.iloc[-1]).all()
    assert result.intervals == {}


def test_recommendation_keeps_baseline_unless_complex_model_clearly_wins():
    metrics = {
        "naive": {"MAE": 100.0, "RMSE": 120.0},
        "mean": {"MAE": 150.0, "RMSE": 170.0},
        "holt_standard": {"MAE": 97.0, "RMSE": 115.0},  # only 3% better: not enough
    }
    assert recommend_model(metrics).model_key == "naive"

    metrics["holt_standard"] = {"MAE": 50.0, "RMSE": 60.0}
    assert recommend_model(metrics).model_key == "holt_standard"


def test_growth_is_undefined_when_previous_total_is_zero():
    assert safe_growth_pct(100.0, 0.0) is None
    assert safe_growth_pct(110.0, 100.0) == pytest.approx(10.0)
