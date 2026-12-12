"""Simple exponential smoothing (level only, no trend) via statsmodels.

The forecast is a flat level that adjusts to recent values, so it cannot drift
up or down on its own. Smoothing parameter is optimised automatically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

import config
from src.forecasting.base import ForecastResult, ModelFitError, validate_training_series
from src.utils import get_logger

logger = get_logger("ses_model")


def fit_ses(y: pd.Series, future_index: pd.DatetimeIndex) -> ForecastResult:
    """Fit simple exponential smoothing and forecast a flat level over ``future_index``."""
    values = validate_training_series(y, config.SES_MIN_OBSERVATIONS)
    try:
        fit = SimpleExpSmoothing(values.to_numpy(), initialization_method="estimated").fit(optimized=True)
    except Exception as exc:  # noqa: BLE001 - statsmodels raises varied errors
        logger.warning("SES fit failed: %s", type(exc).__name__)
        raise ModelFitError("ses could not be fitted.") from exc

    mean_values = np.asarray(fit.forecast(len(future_index)), dtype=float)
    if not np.all(np.isfinite(mean_values)):
        raise ModelFitError("ses produced non-finite forecasts.")

    return ForecastResult(
        model_key="ses",
        mean=pd.Series(mean_values, index=future_index, name="forecast"),
        params={"alpha": float(fit.params["smoothing_level"])},
        aicc=None,
        converged=True,
        fitted=pd.Series(np.asarray(fit.fittedvalues, dtype=float), index=values.index, name="fitted"),
        residuals=pd.Series(np.asarray(fit.resid, dtype=float), index=values.index, name="residual"),
        interval_note="Prediction intervals are not produced for this model.",
    )
