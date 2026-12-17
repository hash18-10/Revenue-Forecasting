"""End-to-end forecasting pipeline: clean, validate, recommend, forecast and summarise."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from src.evaluation import ValidationResult, validate_models
from src.expense_forecast import build_expense_history, forecast_expenses
from src.forecasting.base import ForecastResult
from src.forecasting.baseline_model import previous_year_reference
from src.forecasting.model_selector import Recommendation, fit_with_fallback, recommend_model
from src.preprocessing import CleanedData, ColumnMapping, apply_missing_policy, build_driver_table, clean_dataset
from src.utils import DataValidationError, ModelFitError, fiscal_quarter, get_logger, safe_growth_pct

logger = get_logger("forecast_engine")

AUTO_CHOICE = "auto"


@dataclass
class PipelineResult:
    """Everything the dashboard, scenarios and exports need from one run."""

    cleaned: CleanedData
    history: pd.Series
    train: pd.Series
    future_index: pd.DatetimeIndex
    validation: ValidationResult
    recommendation: Recommendation
    model_choice: str
    missing_policy: str
    used_model_key: str
    forecast: ForecastResult
    fallback_message: str | None
    forecast_table: pd.DataFrame
    quarterly_table: pd.DataFrame
    annual_summary: dict[str, float | None]
    assumptions: list[str] = field(default_factory=list)
    negative_values_clipped: int = 0
    expense_table: pd.DataFrame | None = None


def _interval_columns(forecast: ForecastResult, future_index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Return interval bounds as arrays, using NaN where the model gives none."""
    columns: dict[str, np.ndarray] = {}
    for level in config.INTERVAL_LEVELS:
        pct = int(round(level * 100))
        if level in forecast.intervals:
            lower, upper = forecast.intervals[level]
            columns[f"lower_{pct}"] = np.asarray(lower, dtype=float)
            columns[f"upper_{pct}"] = np.asarray(upper, dtype=float)
        else:
            columns[f"lower_{pct}"] = np.full(len(future_index), np.nan)
            columns[f"upper_{pct}"] = np.full(len(future_index), np.nan)
    return columns


def build_forecast_table(
    forecast: ForecastResult,
    future_index: pd.DatetimeIndex,
    history: pd.Series,
    nonnegative: bool,
) -> tuple[pd.DataFrame, int]:
    """Assemble the monthly forecast table. Returns the table and the count of clipped values."""
    mean = np.asarray(forecast.mean, dtype=float)
    columns = _interval_columns(forecast, future_index)

    clipped = 0
    if nonnegative:
        clipped = int(np.sum(mean < 0))
        mean = np.clip(mean, 0, None)
        for name, values in columns.items():
            columns[name] = np.clip(values, 0, None)

    previous = previous_year_reference(history, future_index).to_numpy(dtype=float)
    growth = [safe_growth_pct(float(f), None if np.isnan(p) else float(p)) for f, p in zip(mean, previous)]

    table = pd.DataFrame(
        {
            "month": future_index,
            "fiscal_quarter": [fiscal_quarter(m.month) for m in future_index],
            "forecast": mean,
            **{name: values for name, values in columns.items()},
            "previous_year_actual": previous,
            "yoy_growth_pct": [np.nan if g is None else g for g in growth],
        }
    )
    return table, clipped


def build_quarterly_table(forecast_table: pd.DataFrame) -> pd.DataFrame:
    """Sum forecasts by fiscal quarter. Intervals are not summed because that would be invalid."""
    grouped = forecast_table.groupby("fiscal_quarter", sort=False).agg(
        forecast=("forecast", "sum"),
        previous_year_actual=("previous_year_actual", lambda s: s.sum(min_count=1)),
    )
    grouped["yoy_growth_pct"] = [
        safe_growth_pct(float(f), None if pd.isna(p) else float(p))
        for f, p in zip(grouped["forecast"], grouped["previous_year_actual"])
    ]
    grouped["yoy_growth_pct"] = grouped["yoy_growth_pct"].astype(float)
    return grouped.reset_index().rename(columns={"fiscal_quarter": "quarter"})


def build_annual_summary(forecast_table: pd.DataFrame, history: pd.Series) -> dict[str, float | None]:
    """Compute headline totals for the forecast year and the observed history."""
    observed = history.dropna()
    history_total = float(observed.sum()) if len(observed) else None
    forecast_total = float(forecast_table["forecast"].sum())
    previous_available = forecast_table["previous_year_actual"].dropna()
    previous_total = float(previous_available.sum()) if len(previous_available) == len(forecast_table) else None
    return {
        "history_total": history_total,
        "forecast_total": forecast_total,
        "forecast_monthly_average": forecast_total / len(forecast_table) if len(forecast_table) else None,
        "previous_year_total": previous_total,
        "growth_pct": safe_growth_pct(forecast_total, previous_total),
        "history_months_observed": int(len(observed)),
    }


def _build_assumptions(cleaned: CleanedData, policy: str, validation: ValidationResult, nonnegative: bool, clipped: int) -> list[str]:
    report = cleaned.report
    items = [
        f"Fiscal year runs October to September. History window {config.HISTORY_START:%b %Y} to Sep 2026; "
        f"forecast window {config.FORECAST_START:%b %Y} to Sep 2027.",
        f"Monthly revenue totals are used. {report.valid_rows} transaction rows were valid; {report.invalid_rows} were excluded.",
        f"Date formats used: {report.date_formats_used or 'not recorded'}. Ambiguous dates default to day-first.",
        f"Missing-month policy: {config.MISSING_POLICY_OPTIONS.get(policy, policy)}. Imputation is applied only to training data.",
        f"Missing months in history: {len(cleaned.missing_months)}. Outlier months flagged (not removed): {len(cleaned.outlier_months)}.",
        f"Validation uses an expanding window: minimum {config.VALIDATION_MIN_TRAIN} training months, "
        f"{config.VALIDATION_HORIZON}-month horizon, step {config.VALIDATION_STEP}. Folds scored: {validation.folds_scored} of {validation.folds_planned}.",
        "The previous-year value is a planning reference only and is not validated.",
        f"Recommendation threshold: a complex model must cut MAE by at least {config.MIN_IMPROVEMENT_OVER_BASELINE:.0%} over the best baseline with RMSE not worse.",
        f"Random seed for simulated intervals: {config.RANDOM_SEED}.",
    ]
    if nonnegative:
        items.append(f"Nonnegative constraint applied. Negative forecast values clipped to zero: {clipped}.")
    else:
        items.append("No nonnegative constraint applied (negative forecasts are shown as produced by the model).")
    return items


def run_forecast_pipeline(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
    model_choice: str = AUTO_CHOICE,
    missing_policy: str = config.DEFAULT_MISSING_POLICY,
    nonnegative: bool = config.NONNEGATIVE_CONSTRAINT_DEFAULT,
    driver_frame: pd.DataFrame | None = None,
) -> PipelineResult:
    """Run the full workflow. Raises DataValidationError when the data cannot support a forecast.

    ``driver_frame`` optionally supplies extra headcount and utilization months (for example
    FY2025 actuals and the FY2027 utilization plan); see ``build_driver_table``.
    """
    if model_choice != AUTO_CHOICE and model_choice not in config.MODEL_KEYS:
        raise ValueError(f"Unknown model choice: {model_choice}")

    cleaned = clean_dataset(frame, mapping)
    history = cleaned.monthly
    # Workbook-level drivers cannot be split by a business filter, so they are used only for unfiltered data.
    drivers = None if mapping.filter_column else build_driver_table(frame, mapping.date_column, driver_frame)
    observed_months = int(history.notna().sum())
    if observed_months < config.VALIDATION_MIN_TRAIN:
        raise DataValidationError(
            f"At least {config.VALIDATION_MIN_TRAIN} months of observed revenue are required; found {observed_months}."
        )

    validation = validate_models(history, model_keys=config.AUTO_CANDIDATE_KEYS, missing_policy=missing_policy, drivers=drivers)
    recommendation = recommend_model(validation.metrics_by_model())
    requested = recommendation.model_key if model_choice == AUTO_CHOICE else model_choice

    future_index = pd.date_range(config.FORECAST_START, periods=config.FORECAST_HORIZON, freq="MS")
    train = apply_missing_policy(history, missing_policy)
    forecast, fallback_message = fit_with_fallback(requested, train, future_index, drivers)

    forecast_table, clipped = build_forecast_table(forecast, future_index, history, nonnegative)
    quarterly = build_quarterly_table(forecast_table)
    annual = build_annual_summary(forecast_table, history)
    assumptions = _build_assumptions(cleaned, missing_policy, validation, nonnegative, clipped)
    if fallback_message:
        assumptions.append(fallback_message)
    assumptions.extend(forecast.notes)

    expense_table = None
    expense_history = None if drivers is None else build_expense_history(frame, mapping.date_column)
    if expense_history is not None:
        try:
            expense_table = forecast_expenses(
                expense_history, drivers, forecast_table.set_index("month")["forecast"], history.index[-1]
            )
            assumptions.append(
                "Expenses: salary cost = recent salary cost per head x forecast headcount; other expenses = median of "
                f"the last {config.EXPENSE_OTHER_MONTHS} months. Contribution = revenue forecast - total expenses."
            )
        except ModelFitError as exc:
            assumptions.append(f"Expense forecast not produced: {exc}")

    logger.info("Forecast generated using %s (requested %s)", forecast.model_key, requested)
    return PipelineResult(
        cleaned=cleaned,
        history=history,
        train=train,
        future_index=future_index,
        validation=validation,
        recommendation=recommendation,
        model_choice=model_choice,
        missing_policy=missing_policy,
        used_model_key=forecast.model_key,
        forecast=forecast,
        fallback_message=fallback_message,
        forecast_table=forecast_table,
        quarterly_table=quarterly,
        annual_summary=annual,
        assumptions=assumptions,
        negative_values_clipped=clipped,
        expense_table=expense_table,
    )
