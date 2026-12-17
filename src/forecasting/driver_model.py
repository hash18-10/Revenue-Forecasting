"""Driver-based forecast: revenue = available days x utilization x headcount x rate.

Headcount grows at its average monthly change over the recent actual months (FY2025 and
FY2026), starting from the latest known headcount. Utilization uses the plan where one is
given, otherwise a recent average. The revenue rate per billable person-day is estimated from
recent months. Available days come from the plan supplied with the data.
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


def _total_headcount(drivers: pd.DataFrame) -> pd.Series:
    return drivers["headcount_offshore"] + drivers["headcount_onshore"].fillna(0.0)


def forecast_headcount(drivers: pd.DataFrame, last_training_month: pd.Timestamp, future_index: pd.DatetimeIndex) -> pd.Series:
    """Total headcount for ``future_index``.

    The monthly growth is the linear-trend slope over the last ``DRIVER_TREND_MONTHS`` actual
    months up to ``last_training_month``. Forecast months with a known headcount use it; the
    others grow from the latest known month before them.
    """
    actual = _total_headcount(drivers.loc[drivers.index <= last_training_month]).dropna()
    trend = actual.iloc[-config.DRIVER_TREND_MONTHS :]
    if len(trend) < 2:
        raise ModelFitError("At least two months of headcount are needed to estimate its trend.")
    slope = float(np.polyfit(_month_number(trend.index), trend.to_numpy(float), 1)[0])

    known = drivers["known_headcount"].reindex(future_index) if "known_headcount" in drivers else pd.Series(np.nan, index=future_index)
    anchor_number, anchor_value = _month_number(trend.index[-1:])[0], float(trend.iloc[-1])
    values = []
    for month, month_number in zip(future_index, _month_number(future_index)):
        if pd.notna(known[month]):
            anchor_number, anchor_value = month_number, float(known[month])
            values.append(anchor_value)
        else:
            values.append(max(anchor_value + slope * (month_number - anchor_number), 0.0))
    return pd.Series(values, index=future_index, name="headcount")


def _estimate_rate(revenue: pd.Series, recent: pd.DataFrame) -> float:
    """Revenue per billable person-day for total headcount, by least squares over the recent months.

    Separate offshore and onshore rates are not identifiable here: onshore headcount is 0 to 2
    people, so the fitted onshore rate is negative or implausibly large.
    """
    scale = (recent["available_days"] * recent["utilization"]).to_numpy(float)
    total = _total_headcount(recent).to_numpy(float)
    rate = float(np.linalg.lstsq((total * scale).reshape(-1, 1), revenue.to_numpy(float), rcond=None)[0][0])
    if not (np.isfinite(rate) and rate > 0):
        raise ModelFitError("Revenue per billable day could not be estimated from the recent months.")
    return rate


def fit_driver_forecast(y: pd.Series, future_index: pd.DatetimeIndex, drivers: pd.DataFrame) -> ForecastResult:
    """Forecast revenue from operational drivers.

    ``drivers`` is indexed by month and holds the columns in ``DRIVER_COLUMNS``, and optionally
    ``planned_utilization`` and ``known_headcount`` for forecast months. Only months up to the
    end of training are used to estimate the headcount trend, utilization and the rate.
    """
    values = validate_training_series(y, config.DRIVER_MIN_OBSERVATIONS)
    history = drivers.reindex(values.index)[list(DRIVER_COLUMNS)]
    if history.isna().any().any():
        raise ModelFitError("Driver data is missing for some training months.")

    planned_days = drivers.reindex(future_index)["available_days"]
    if planned_days.isna().any():
        raise ModelFitError("Available days are not planned for every forecast month.")

    recent = history.iloc[-config.DRIVER_RECENT_MONTHS :]
    future_headcount = forecast_headcount(drivers, values.index[-1], future_index)

    recent_utilization = float(recent["utilization"].mean())
    planned = (
        drivers["planned_utilization"].reindex(future_index)
        if "planned_utilization" in drivers
        else pd.Series(np.nan, index=future_index)
    )
    future_utilization = planned.fillna(recent_utilization)
    rate = _estimate_rate(values.reindex(recent.index), recent)

    mean_values = planned_days.to_numpy(float) * future_utilization.to_numpy(float) * future_headcount.to_numpy(float) * rate
    fitted_values = history["available_days"] * history["utilization"] * _total_headcount(history) * rate

    planned_months = int(planned.notna().sum())
    return ForecastResult(
        model_key="driver",
        mean=pd.Series(mean_values, index=future_index, name="forecast"),
        params={
            "utilization": float(future_utilization.mean()),
            "revenue_per_billable_day": rate,
            "headcount_end": float(future_headcount.iloc[-1]),
        },
        converged=True,
        fitted=pd.Series(fitted_values.to_numpy(float), index=values.index, name="fitted"),
        residuals=(values - fitted_values).rename("residual"),
        interval_note="Prediction intervals are not produced for this model.",
        notes=[
            f"Total headcount grows at its {config.DRIVER_TREND_MONTHS}-month linear-trend rate from the latest known "
            f"headcount. Planned utilization is used for {planned_months} of {len(future_index)} forecast months; "
            "the rest use the recent average. Available days come from the plan. Onshore headcount is too small to "
            "estimate a separate rate, so one rate applies to total headcount."
        ],
    )
