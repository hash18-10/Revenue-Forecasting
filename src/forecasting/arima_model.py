"""ARIMA forecasting via statsmodels with a conservative, limited order search.

The ADF test picks the differencing order where it is testable. Each candidate
is fitted inside a try block, must report convergence and a finite AICc, and
the lowest-AICc converged candidate wins. Warnings from fitting are recorded.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

import config
from src.forecasting.base import ForecastResult, ModelFitError, validate_training_series
from src.utils import get_logger

logger = get_logger("arima_model")


def check_stationarity(values: np.ndarray) -> bool | None:
    """Return True if stationary, False if not, or None when the sample is too short to test."""
    if len(values) < config.ADF_MIN_OBSERVATIONS:
        return None
    p_value = adfuller(values, autolag="AIC")[1]
    return bool(p_value < config.ADF_SIGNIFICANCE)


def candidate_orders(stationary: bool | None) -> list[tuple[int, int, int]]:
    """Return the limited (p, d, q) search space for the stationarity result.

    Differencing (d=1) is considered only when the ADF test shows non-stationarity.
    Otherwise d=0 is used, which keeps the search conservative on short series.
    """
    target_d = 1 if stationary is False else 0
    return [order for order in config.ARIMA_ORDER_CANDIDATES if order[1] == target_d]


def _fit_candidate(values: np.ndarray, order: tuple[int, int, int]):
    """Fit one ARIMA order and return (result, aicc, converged, warning messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ARIMA(values, order=order).fit()
    messages = sorted({str(item.message) for item in caught})
    retvals = getattr(result, "mle_retvals", None) or {}
    converged = bool(retvals.get("converged", False))
    aicc = float(result.aicc) if np.isfinite(getattr(result, "aicc", np.nan)) else None
    return result, aicc, converged, messages


def fit_arima(y: pd.Series, future_index: pd.DatetimeIndex) -> ForecastResult:
    """Select an ARIMA order by AICc among converged candidates and forecast ``future_index``."""
    series = validate_training_series(y, config.ARIMA_MIN_OBSERVATIONS)
    values = series.to_numpy()
    stationary = check_stationarity(values)
    orders = candidate_orders(stationary)

    best = None
    rejected: list[str] = []
    for order in orders:
        try:
            result, aicc, converged, messages = _fit_candidate(values, order)
        except Exception as exc:  # noqa: BLE001 - each candidate may fail independently
            rejected.append(f"ARIMA{order}: {type(exc).__name__}")
            continue
        if not converged or aicc is None:
            rejected.append(f"ARIMA{order}: did not converge")
            continue
        if best is None or aicc < best["aicc"]:
            best = {"order": order, "result": result, "aicc": aicc, "messages": messages}

    if best is None:
        logger.warning("No ARIMA candidate converged among %d orders", len(orders))
        raise ModelFitError("No ARIMA configuration converged on this data.")

    result = best["result"]
    forecast = result.get_forecast(steps=len(future_index))
    mean = pd.Series(np.asarray(forecast.predicted_mean, dtype=float), index=future_index, name="forecast")

    intervals = {}
    for level in config.INTERVAL_LEVELS:
        bounds = np.asarray(forecast.conf_int(alpha=1.0 - level), dtype=float)
        intervals[level] = (
            pd.Series(bounds[:, 0], index=future_index, name=f"lower_{int(level * 100)}"),
            pd.Series(bounds[:, 1], index=future_index, name=f"upper_{int(level * 100)}"),
        )

    fitted = np.asarray(result.fittedvalues, dtype=float)
    residuals = np.asarray(result.resid, dtype=float)
    fitted_index = series.index[len(series) - len(fitted):]
    order = best["order"]
    notes = [f"Selected ARIMA{order} by lowest AICc among converged candidates."]
    if stationary is None:
        notes.append("Too few observations for an ADF stationarity test; d=0 candidates used.")
    elif stationary is False:
        notes.append("ADF test indicates non-stationarity; differenced (d=1) candidates used.")
    if best["messages"]:
        notes.append("Fitting warnings were recorded; the selected model converged.")
    notes.extend(rejected)

    return ForecastResult(
        model_key="arima",
        mean=mean,
        intervals=intervals,
        interval_note="Model-based ARIMA intervals (statsmodels forecast error variance).",
        params={name: float(value) for name, value in zip(result.param_names, result.params)},
        aicc=best["aicc"],
        converged=True,
        fitted=pd.Series(fitted, index=fitted_index, name="fitted"),
        residuals=pd.Series(residuals, index=fitted_index, name="residual"),
        notes=notes,
    )
