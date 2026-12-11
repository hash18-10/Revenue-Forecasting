"""Holt's exponential smoothing (linear trend, standard and damped) via statsmodels.

Smoothing parameters are optimised automatically. No seasonal component is
used: one year of monthly history cannot establish recurring annual seasonality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import config
from src.forecasting.base import ForecastResult, ModelFitError, validate_training_series
from src.utils import get_logger

logger = get_logger("holt_model")


def fit_holt(y: pd.Series, future_index: pd.DatetimeIndex, damped: bool) -> ForecastResult:
    """Fit Holt's linear trend model and forecast over ``future_index``.

    Intervals come from simulating the fitted model with bootstrapped in-sample
    residuals. They are provided only when enough residuals exist.
    """
    model_key = "holt_damped" if damped else "holt_standard"
    values = validate_training_series(y, config.HOLT_MIN_OBSERVATIONS)
    try:
        fit = ExponentialSmoothing(
            values.to_numpy(),
            trend="add",
            damped_trend=damped,
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
    except Exception as exc:  # noqa: BLE001 - statsmodels raises varied errors
        logger.warning("Holt fit failed for %s: %s", model_key, type(exc).__name__)
        raise ModelFitError(f"{model_key} could not be fitted.") from exc

    mean_values = np.asarray(fit.forecast(len(future_index)), dtype=float)
    if not np.all(np.isfinite(mean_values)):
        raise ModelFitError(f"{model_key} produced non-finite forecasts.")

    fitted_values = np.asarray(fit.fittedvalues, dtype=float)
    residuals = np.asarray(fit.resid, dtype=float)
    result = ForecastResult(
        model_key=model_key,
        mean=pd.Series(mean_values, index=future_index, name="forecast"),
        params={name: float(value) for name, value in fit.params.items() if _is_finite_scalar(value)},
        aicc=_finite_or_none(getattr(fit, "aicc", None)),
        converged=True,
        fitted=pd.Series(fitted_values, index=values.index, name="fitted"),
        residuals=pd.Series(residuals, index=values.index, name="residual"),
    )

    if len(residuals) >= config.HOLT_MIN_RESIDUALS_FOR_INTERVALS:
        result.intervals = _simulated_intervals(fit, len(future_index), future_index)
        result.interval_note = "Simulated from fitted Holt model with bootstrapped residuals."
    else:
        result.interval_note = (
            f"Prediction intervals unavailable: at least {config.HOLT_MIN_RESIDUALS_FOR_INTERVALS} "
            "residuals are required for a reliable simulation."
        )
    return result


def _simulated_intervals(fit, steps: int, future_index: pd.DatetimeIndex) -> dict[float, tuple[pd.Series, pd.Series]]:
    """Derive configured interval levels from simulated future paths."""
    paths = fit.simulate(
        steps,
        anchor="end",
        repetitions=config.HOLT_SIMULATION_REPETITIONS,
        error="add",
        random_errors="bootstrap",
        random_state=config.RANDOM_SEED,
    )
    paths = np.asarray(paths, dtype=float)
    intervals: dict[float, tuple[pd.Series, pd.Series]] = {}
    for level in config.INTERVAL_LEVELS:
        tail = (1.0 - level) / 2.0
        lower = np.quantile(paths, tail, axis=1)
        upper = np.quantile(paths, 1.0 - tail, axis=1)
        intervals[level] = (
            pd.Series(lower, index=future_index, name=f"lower_{int(level * 100)}"),
            pd.Series(upper, index=future_index, name=f"upper_{int(level * 100)}"),
        )
    return intervals


def _is_finite_scalar(value: object) -> bool:
    """Return True for finite numeric scalars (skips arrays and NaN placeholders)."""
    return np.isscalar(value) and isinstance(value, (int, float, np.floating, np.integer)) and bool(np.isfinite(value))


def _finite_or_none(value: object) -> float | None:
    """Convert to float, returning None for missing or non-finite values."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None
