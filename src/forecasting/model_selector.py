"""Model dispatch, fallback handling and the transparent recommendation rule."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import config
from src.forecasting.arima_model import fit_arima
from src.forecasting.base import ForecastResult, ModelFitError
from src.forecasting.baseline_model import fit_mean, fit_naive
from src.forecasting.driver_model import fit_driver_forecast
from src.forecasting.holt_model import fit_holt
from src.forecasting.ses_model import fit_ses
from src.utils import get_logger

logger = get_logger("model_selector")


def fit_and_forecast(
    model_key: str,
    y: pd.Series,
    future_index: pd.DatetimeIndex,
    drivers: pd.DataFrame | None = None,
) -> ForecastResult:
    """Fit the named model on ``y`` and forecast ``future_index``.

    ``drivers`` (monthly headcount, utilization and available days) is required only by ``driver``.
    """
    if model_key == "driver":
        if drivers is None:
            raise ModelFitError("Driver data (headcount, utilization, available days) is not available in this dataset.")
        return fit_driver_forecast(y, future_index, drivers)
    if model_key == "ses":
        return fit_ses(y, future_index)
    if model_key == "holt_standard":
        return fit_holt(y, future_index, damped=False)
    if model_key == "holt_damped":
        return fit_holt(y, future_index, damped=True)
    if model_key == "arima":
        return fit_arima(y, future_index)
    if model_key == "naive":
        return fit_naive(y, future_index)
    if model_key == "mean":
        return fit_mean(y, future_index)
    raise ValueError(f"Unknown model key: {model_key}")


def fit_with_fallback(
    model_key: str,
    y: pd.Series,
    future_index: pd.DatetimeIndex,
    drivers: pd.DataFrame | None = None,
) -> tuple[ForecastResult, str | None]:
    """Fit ``model_key``; on failure fall back to the naive baseline.

    Returns the forecast and an optional message describing the fallback.
    """
    try:
        return fit_and_forecast(model_key, y, future_index, drivers), None
    except (ModelFitError, ValueError, FloatingPointError, RuntimeError) as exc:
        label = config.MODEL_LABELS.get(model_key, model_key)
        message = f"{label} could not be fitted ({type(exc).__name__}); the {config.MODEL_LABELS[config.FALLBACK_MODEL_KEY]} baseline was used instead."
        logger.warning("Fallback from %s to %s", model_key, config.FALLBACK_MODEL_KEY)
        fallback = fit_and_forecast(config.FALLBACK_MODEL_KEY, y, future_index)
        return fallback, message


@dataclass
class Recommendation:
    """Outcome of the model recommendation rule."""

    model_key: str
    reason: str
    ranking: list[str] = field(default_factory=list)


def recommend_model(metrics: dict[str, dict[str, float]]) -> Recommendation:
    """Recommend a model from validation metrics.

    ``metrics`` maps model key to a dict with at least ``MAE`` and ``RMSE``.
    Models are ranked by MAE, then by complexity, then by RMSE. The best
    baseline is the reference. A complex model replaces it only if its MAE is
    at least ``MIN_IMPROVEMENT_OVER_BASELINE`` lower and its RMSE is not worse.
    """
    if not metrics:
        return Recommendation(config.FALLBACK_MODEL_KEY, "No validation results were available; the naive baseline is shown.")

    complexity = config.MODEL_COMPLEXITY
    ranking = sorted(metrics, key=lambda k: (metrics[k]["MAE"], complexity.get(k, 0), metrics[k]["RMSE"]))

    baselines = [k for k in ranking if k in config.BASELINE_MODEL_KEYS]
    if not baselines:
        best = ranking[0]
        return Recommendation(best, f"{config.MODEL_LABELS[best]} had the lowest validation MAE.", ranking)

    reference = baselines[0]
    best_overall = ranking[0]
    if best_overall in config.BASELINE_MODEL_KEYS:
        return Recommendation(
            reference,
            f"{config.MODEL_LABELS[reference]} had the lowest validation error; no complex model beat it.",
            ranking,
        )

    ref_mae = metrics[reference]["MAE"]
    cand = metrics[best_overall]
    if ref_mae > 0:
        improvement = (ref_mae - cand["MAE"]) / ref_mae
    else:
        improvement = 0.0
    if improvement >= config.MIN_IMPROVEMENT_OVER_BASELINE and cand["RMSE"] <= metrics[reference]["RMSE"]:
        return Recommendation(
            best_overall,
            f"{config.MODEL_LABELS[best_overall]} reduced validation MAE by {improvement:.1%} against the "
            f"{config.MODEL_LABELS[reference]} baseline, with RMSE not worse.",
            ranking,
        )
    return Recommendation(
        reference,
        f"{config.MODEL_LABELS[best_overall]} did not beat the {config.MODEL_LABELS[reference]} baseline by "
        f"the required {config.MIN_IMPROVEMENT_OVER_BASELINE:.0%} MAE margin, so the baseline is recommended.",
        ranking,
    )
