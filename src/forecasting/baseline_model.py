"""Baseline forecasts: last observed value, historical mean and previous-year reference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting.base import ForecastResult, validate_training_series


def fit_naive(y: pd.Series, future_index: pd.DatetimeIndex) -> ForecastResult:
    """Forecast every future month with the last observed revenue."""
    values = validate_training_series(y, 1)
    last = float(values.iloc[-1])
    fitted = values.shift(1).dropna()
    return ForecastResult(
        model_key="naive",
        mean=pd.Series(last, index=future_index, name="forecast"),
        fitted=fitted.rename("fitted"),
        residuals=(values.loc[fitted.index] - fitted).rename("residual"),
        converged=True,
        notes=["Naive forecast: last observed month repeated. No intervals are produced for this baseline."],
    )


def fit_mean(y: pd.Series, future_index: pd.DatetimeIndex) -> ForecastResult:
    """Forecast every future month with the historical mean."""
    values = validate_training_series(y, 1)
    average = float(values.mean())
    fitted = pd.Series(average, index=values.index, name="fitted")
    return ForecastResult(
        model_key="mean",
        mean=pd.Series(average, index=future_index, name="forecast"),
        params={"mean": average},
        fitted=fitted,
        residuals=(values - average).rename("residual"),
        converged=True,
        notes=["Historical mean forecast. No intervals are produced for this baseline."],
    )


def previous_year_reference(history: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Return the revenue from the same month one year earlier (NaN where unknown).

    This is a planning reference only. With one financial year of history it
    cannot be validated and is never used for model recommendation.
    """
    shifted = future_index - pd.DateOffset(months=12)
    values = history.reindex(shifted).to_numpy(dtype=float)
    return pd.Series(values, index=future_index, name="previous_year")
