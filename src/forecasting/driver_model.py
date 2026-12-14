"""Driver-based forecast: revenue = available days x utilization x headcount x rate.

Total headcount is extrapolated from its recent linear trend. Utilization is a recent average. The revenue rate per billable person-day is estimated from recent months.
Available days come from the plan supplied with the data, so they are known for every forecast month.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.forecasting.base import ForecastResult, ModelFitError, validate_training_series

DRIVER_COLUMNS: tuple[str, ...] = (
    "headcount_offshore",
    "headcount_onshore",
    "utilization",
    "available_days",
)


def _month_number(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(index.year * 12 + index.month, dtype=float)


def _extrapolate_headcount(
    trend_values: pd.Series, trend_index: pd.DatetimeIndex, future_index: pd.DatetimeIndex
) -> np.ndarray:
    last_month = _month_number(trend_index[-1:])[0]
    slope, intercept = np.polyfit(_month_number(trend_index) - last_month, trend_values.to_numpy(float), 1)
    return np.maximum(intercept + slope * (_month_number(future_index) - last_month), 0.0)


def _estimate_rate(revenue: pd.Series, recent: pd.DataFrame) -> float:
    """Revenue per billable person-day for total headcount, by least squares over the recent months.

    Separate offshore and onshore rates are not identifiable here: onshore headcount is 0 to 2
    people, so the fitted onshore rate is negative or implausibly large.
    """
    scale = (recent["available_days"] * recent["utilization"]).to_numpy(float)
    total = (recent["headcount_offshore"] + recent["headcount_onshore"]).to_numpy(float)
    rate = float(np.linalg.lstsq((total * scale).reshape(-1, 1), revenue.to_numpy(float), rcond=None)[0][0])
    if not (np.isfinite(rate) and rate > 0):
        raise ModelFitError("Revenue per billable day could not be estimated from the recent months.")
    return rate


def fit_driver_forecast(y: pd.Series, future_index: pd.DatetimeIndex, drivers: pd.DataFrame) -> ForecastResult:
    """Forecast revenue from operational drivers.

    ``drivers`` is indexed by month and holds the columns in ``DRIVER_COLUMNS``. Only
    training months are used to estimate trends, utilization and the rate.
    Future months use only their planned ``available_days``.
    """
    values = validate_training_series(y, config.DRIVER_MIN_OBSERVATIONS)
    history = drivers.reindex(values.index)[list(DRIVER_COLUMNS)]
    if history.isna().any().any():
        raise ModelFitError("Driver data is missing for some training months.")

    planned_days = drivers.reindex(future_index)["available_days"]
    if planned_days.isna().any():
        raise ModelFitError("Available days are not planned for every forecast month.")

    total = history["headcount_offshore"] + history["headcount_onshore"]
    trend = total.iloc[-config.DRIVER_TREND_MONTHS :]
    recent = history.iloc[-config.DRIVER_RECENT_MONTHS :]
    future_headcount = _extrapolate_headcount(trend, trend.index, future_index)

    utilization = float(recent["utilization"].mean())
    rate = _estimate_rate(values.reindex(recent.index), recent)

    days = planned_days.to_numpy(float)
    mean_values = days * utilization * future_headcount * rate
    fitted_values = history["available_days"] * history["utilization"] * total * rate

    return ForecastResult(
        model_key="driver",
        mean=pd.Series(mean_values, index=future_index, name="forecast"),
        params={
            "utilization": utilization,
            "revenue_per_billable_day": rate,
        },
        converged=True,
        fitted=pd.Series(fitted_values.to_numpy(float), index=values.index, name="fitted"),
        residuals=(values - fitted_values).rename("residual"),
        interval_note="Prediction intervals are not produced for this model.",
        notes=[
            "Offshore and onshore headcount are summed and extrapolated from their linear trend; utilization is a "
            "recent average; available days come from the plan. Onshore headcount is too small to estimate a "
            "separate rate, so one rate applies to total headcount."
        ],
    )
