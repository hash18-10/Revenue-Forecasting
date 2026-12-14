"""Rolling-origin validation and regression metrics.

Each fold trains on an expanding window and forecasts the next ``horizon``
months. Missing-month handling is applied to each training slice only, so no
future information leaks into a fold. A fold is scored only when every model
produced a forecast for it, which keeps the comparison on identical periods.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

import config
from src.forecasting.model_selector import fit_and_forecast
from src.preprocessing import apply_missing_policy
from src.utils import DataValidationError, get_logger

logger = get_logger("evaluation")

METRIC_COLUMNS: tuple[str, ...] = ("MAE", "RMSE", "MAPE", "WAPE")


def rolling_origin_folds(n_obs: int, min_train: int, horizon: int, step: int) -> list[tuple[int, int]]:
    """Return (train_end, test_end) positional bounds for each expanding-window fold."""
    folds = []
    for train_end in range(min_train, n_obs - horizon + 1, step):
        folds.append((train_end, train_end + horizon))
    return folds


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    """Compute MAE, RMSE, MAPE and WAPE.

    MAPE uses only nonzero actuals and is None if none exist. WAPE is
    sum(|error|) / sum(|actual|) and is None when the actual total is zero.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    abs_err = np.abs(actual - predicted)

    nonzero = actual != 0
    mape = float(np.mean(abs_err[nonzero] / np.abs(actual[nonzero])) * 100.0) if nonzero.any() else None
    total_actual = float(np.abs(actual).sum())
    wape = float(abs_err.sum() / total_actual * 100.0) if total_actual > 0 else None

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(root_mean_squared_error(actual, predicted)),
        "MAPE": mape,
        "WAPE": wape,
    }


@dataclass
class ValidationResult:
    """Outcome of rolling-origin validation across models."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    failures: pd.DataFrame
    folds_scored: int
    folds_planned: int
    warnings: list[str] = field(default_factory=list)

    def metrics_by_model(self) -> dict[str, dict[str, float]]:
        """Return metrics keyed by model, excluding models without a score."""
        result: dict[str, dict[str, float]] = {}
        for model_key, row in self.metrics.iterrows():
            if pd.notna(row["MAE"]) and pd.notna(row["RMSE"]):
                result[str(model_key)] = {"MAE": float(row["MAE"]), "RMSE": float(row["RMSE"])}
        return result


def validate_models(
    series: pd.Series,
    model_keys: tuple[str, ...] = config.MODEL_KEYS,
    missing_policy: str = config.DEFAULT_MISSING_POLICY,
    min_train: int = config.VALIDATION_MIN_TRAIN,
    horizon: int = config.VALIDATION_HORIZON,
    step: int = config.VALIDATION_STEP,
    drivers: pd.DataFrame | None = None,
) -> ValidationResult:
    """Run rolling-origin validation for ``model_keys`` on a monthly series."""
    planned = rolling_origin_folds(len(series), min_train, horizon, step)
    warnings: list[str] = []
    if len(series) < config.SHORT_HISTORY_MONTHS:
        warnings.append(
            f"History has {len(series)} months (fewer than {config.SHORT_HISTORY_MONTHS}); "
            "validation results are indicative only."
        )

    prediction_rows: list[dict] = []
    failure_rows: list[dict] = []
    fold_scores: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    for fold_no, (train_end, test_end) in enumerate(planned, start=1):
        test = series.iloc[train_end:test_end]
        if test.isna().any():
            failure_rows.append({"fold": fold_no, "model": "all", "reason": "Test months contain missing revenue; fold skipped."})
            continue
        try:
            train = apply_missing_policy(series.iloc[:train_end], missing_policy)
        except DataValidationError as exc:
            failure_rows.append({"fold": fold_no, "model": "all", "reason": str(exc)})
            continue

        forecasts: dict[str, np.ndarray] = {}
        fold_ok = True
        for model_key in model_keys:
            try:
                result = fit_and_forecast(model_key, train, test.index, drivers)
                forecasts[model_key] = np.asarray(result.mean, dtype=float)
            except Exception as exc:  # noqa: BLE001 - one model's failure must not stop the others
                fold_ok = False
                failure_rows.append({"fold": fold_no, "model": model_key, "reason": f"{type(exc).__name__}: {exc}"})
                logger.warning("Validation fold %d failed for %s", fold_no, model_key)

        if not fold_ok:
            continue
        fold_scores[(train_end, test_end)] = forecasts
        for model_key, predicted in forecasts.items():
            for month, actual_value, predicted_value in zip(test.index, test.to_numpy(float), predicted):
                prediction_rows.append(
                    {
                        "fold": fold_no,
                        "model": model_key,
                        "month": month,
                        "actual": float(actual_value),
                        "predicted": float(predicted_value),
                    }
                )

    metric_rows = []
    for model_key in model_keys:
        actuals, preds = [], []
        for (train_end, test_end), forecasts in fold_scores.items():
            actuals.append(series.iloc[train_end:test_end].to_numpy(float))
            preds.append(forecasts[model_key])
        if actuals:
            scores = regression_metrics(np.concatenate(actuals), np.concatenate(preds))
        else:
            scores = {column: None for column in METRIC_COLUMNS}
        metric_rows.append({"model": model_key, "label": config.MODEL_LABELS[model_key], **scores, "folds": len(actuals)})

    metrics = pd.DataFrame(metric_rows).set_index("model")
    if not fold_scores:
        warnings.append("No validation fold could be scored; no model is recommended from validation.")
    elif len(fold_scores) < len(planned):
        warnings.append(f"{len(planned) - len(fold_scores)} of {len(planned)} folds were dropped so all models compare on the same periods.")

    return ValidationResult(
        metrics=metrics,
        predictions=pd.DataFrame(prediction_rows),
        failures=pd.DataFrame(failure_rows, columns=["fold", "model", "reason"]),
        folds_scored=len(fold_scores),
        folds_planned=len(planned),
        warnings=warnings,
    )
