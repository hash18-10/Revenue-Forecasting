"""Shared result type for all forecasting models."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.utils import ModelFitError

__all__ = ["ForecastResult", "ModelFitError", "validate_training_series"]


@dataclass
class ForecastResult:
    """Forecast, optional prediction intervals and diagnostics from one model fit.

    ``intervals`` maps a confidence level (for example 0.80) to a (lower, upper)
    pair. It is empty when the model cannot supply reliable intervals, and
    ``interval_note`` explains why.
    """

    model_key: str
    mean: pd.Series
    intervals: dict[float, tuple[pd.Series, pd.Series]] = field(default_factory=dict)
    interval_note: str = ""
    params: dict[str, float] = field(default_factory=dict)
    aicc: float | None = None
    converged: bool | None = None
    fitted: pd.Series | None = None
    residuals: pd.Series | None = None
    notes: list[str] = field(default_factory=list)


def validate_training_series(series: pd.Series, minimum: int) -> pd.Series:
    """Ensure a training series is numeric, gap-free and long enough to fit."""
    if series.isna().any():
        raise ModelFitError("Training data contains missing values; apply a missing-month policy first.")
    if len(series) < minimum:
        raise ModelFitError(f"At least {minimum} observations are required, got {len(series)}.")
    values = series.astype(float)
    if not values.map(lambda value: pd.notna(value) and abs(value) < float("inf")).all():
        raise ModelFitError("Training data contains non-finite values.")
    return values
