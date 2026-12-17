"""Data preprocessing: validation, duplicate flags, monthly aggregation and fiscal window checks.

Nothing is deleted or zero-filled silently. Duplicates and outliers are flagged
for review, and missing months are reported and handled only through an
explicit policy. Imputation is applied per training slice (see
``apply_missing_policy``), so validation never sees future revenue.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import config
from src.data_loader import apply_filter, parse_dates, parse_revenue
from src.utils import DataValidationError, get_logger

logger = get_logger("preprocessing")


@dataclass(frozen=True)
class ColumnMapping:
    """Columns chosen by the user (or detected) for the revenue dataset."""

    date_column: str
    revenue_column: str
    filter_column: str | None = None
    filter_values: tuple[str, ...] = ()

    def validate(self, columns: list[str]) -> None:
        """Ensure the mapped columns exist and that date and revenue differ."""
        required = {self.date_column, self.revenue_column}
        if self.filter_column:
            required.add(self.filter_column)
        missing = sorted(column for column in required if column not in columns)
        if missing:
            raise DataValidationError(f"Mapped column(s) not found in the dataset: {', '.join(missing)}.")
        if self.date_column == self.revenue_column:
            raise DataValidationError("The date and revenue columns must be different.")


@dataclass
class CleaningReport:
    """Counts and warnings describing data quality after cleaning."""

    total_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    potential_duplicate_rows: int = 0
    negative_revenue_rows: int = 0
    out_of_window_rows: int = 0
    date_formats_used: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class CleanedData:
    """Output of cleaning: transaction-level and monthly views of the history."""

    transactions: pd.DataFrame
    invalid_rows: pd.DataFrame
    monthly_observed: pd.DataFrame
    monthly: pd.Series
    missing_months: list[pd.Timestamp]
    outlier_months: list[pd.Timestamp]
    report: CleaningReport


def history_index() -> pd.DatetimeIndex:
    """Return the 12 month-start timestamps of the historical financial year."""
    return pd.date_range(pd.Timestamp(config.HISTORY_START), periods=config.HISTORY_MONTHS, freq="MS")


def prepare_transactions(frame: pd.DataFrame, mapping: ColumnMapping) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Parse dates and revenue for each row, separating valid and invalid records.

    Returns the valid rows, the invalid rows with a reason, and the date format used.
    """
    mapping.validate(list(frame.columns))
    working = frame.copy()
    working["_is_potential_duplicate"] = frame.duplicated(keep=False).to_numpy()

    parsed_dates, date_format = parse_dates(working[mapping.date_column])
    revenue = parse_revenue(working[mapping.revenue_column])

    reasons = pd.Series("", index=working.index, dtype="object")
    raw_date_blank = working[mapping.date_column].isna()
    raw_revenue_blank = working[mapping.revenue_column].isna()
    reasons[raw_date_blank] = "missing date"
    reasons[~raw_date_blank & parsed_dates.isna()] = "unreadable date"
    reasons[(reasons == "") & raw_revenue_blank] = "missing revenue"
    reasons[(reasons == "") & revenue.isna()] = "non-numeric revenue"

    working["month"] = parsed_dates.dt.to_period("M").dt.to_timestamp() if parsed_dates.notna().any() else pd.NaT
    working["revenue"] = revenue
    invalid_mask = reasons != ""
    invalid = working.loc[invalid_mask].assign(invalid_reason=reasons[invalid_mask])
    valid = working.loc[~invalid_mask].copy()
    return valid, invalid, date_format


def aggregate_monthly(valid: pd.DataFrame) -> pd.DataFrame:
    """Sum revenue by calendar month. Multiple transactions per month are kept in the count."""
    if valid.empty:
        return pd.DataFrame(columns=["revenue", "transaction_count"], index=pd.DatetimeIndex([], name="month"))
    grouped = valid.groupby("month").agg(revenue=("revenue", "sum"), transaction_count=("revenue", "size"))
    return grouped.sort_index()


def build_monthly_series(monthly_observed: pd.DataFrame) -> pd.Series:
    """Align observed monthly totals to the 12-month FY window, leaving gaps as NaN."""
    index = history_index()
    series = monthly_observed["revenue"].reindex(index).astype(float)
    series.index.name = "month"
    series.name = "revenue"
    return series


def find_missing_months(series: pd.Series) -> list[pd.Timestamp]:
    """Return months within the window that have no revenue."""
    return [pd.Timestamp(month) for month in series.index[series.isna()]]


def detect_outlier_months(series: pd.Series, multiplier: float = config.OUTLIER_IQR_MULTIPLIER) -> list[pd.Timestamp]:
    """Flag months outside the IQR fences. Flagged months are kept, never removed."""
    observed = series.dropna()
    if len(observed) < 4:
        return []
    q1, q3 = observed.quantile(0.25), observed.quantile(0.75)
    spread = q3 - q1
    lower, upper = q1 - multiplier * spread, q3 + multiplier * spread
    flagged = observed[(observed < lower) | (observed > upper)]
    return [pd.Timestamp(month) for month in flagged.index]


def apply_missing_policy(series: pd.Series, policy: str) -> pd.Series:
    """Fill missing months according to an explicit policy.

    Call this on a training slice only. Filling uses past values in that slice
    (plus a backward fill for leading gaps inside the slice), so evaluation
    never borrows information from later months.
    """
    if policy not in config.MISSING_POLICY_OPTIONS:
        raise ValueError(f"Unknown missing-month policy: {policy}")
    if not series.isna().any():
        return series.astype(float)
    if policy == "stop":
        raise DataValidationError("Missing months must be resolved before forecasting. Choose a handling method.")
    if policy == "explicit_zero":
        return series.fillna(0.0).astype(float)
    if policy == "forward_fill":
        return series.ffill().bfill().astype(float)
    return series.interpolate(method="linear", limit_direction="forward").bfill().ffill().astype(float)


def build_driver_table(
    frame: pd.DataFrame, date_column: str, supplement: pd.DataFrame | None = None
) -> pd.DataFrame | None:
    """Monthly headcount, utilization and available days, or None if not present.

    Offshore and onshore headcount are kept separate. Utilization is a fraction (for example
    0.89). Expects one row per month; duplicate months are averaged. ``supplement`` (same
    column names, with ``config.REVENUE_DATE_COLUMN`` as its date column) adds months and
    takes precedence over the workbook where it has values.

    Values for months from ``config.FORECAST_START`` onwards are also copied to
    ``planned_utilization`` and ``known_headcount``. The driver model uses only these
    columns for forecast months, so rolling validation inside the history never sees
    actual drivers for its test months.
    """
    columns = {
        "headcount_offshore": config.DRIVER_OFFSHORE_COLUMN,
        "headcount_onshore": config.DRIVER_ONSHORE_COLUMN,
        "utilization": config.DRIVER_UTILIZATION_COLUMN,
        "available_days": config.DRIVER_AVAILABLE_DAYS_COLUMN,
    }

    def _monthly(source: pd.DataFrame, source_date: str) -> pd.DataFrame | None:
        if source_date not in source.columns:
            return None
        present = {name: column for name, column in columns.items() if column in source.columns}
        if not present:
            return None
        months = parse_dates(source[source_date])[0].dt.to_period("M").dt.to_timestamp()
        values = pd.DataFrame({name: pd.to_numeric(source[column], errors="coerce") for name, column in present.items()})
        values = values.loc[months.notna()].groupby(months[months.notna()]).mean()
        return values.reindex(columns=list(columns))

    workbook = _monthly(frame, date_column) if all(c in frame.columns for c in columns.values()) else None
    if workbook is None:
        return None
    extra = _monthly(supplement, config.REVENUE_DATE_COLUMN) if supplement is not None else None
    table = workbook if extra is None else extra.combine_first(workbook)
    table = table.sort_index()
    table.index.name = "month"

    in_forecast = table.index >= pd.Timestamp(config.FORECAST_START)
    total = table["headcount_offshore"] + table["headcount_onshore"].fillna(0.0)
    table["planned_utilization"] = table["utilization"].where(in_forecast)
    table["known_headcount"] = total.where(in_forecast)
    return table


def clean_dataset(frame: pd.DataFrame, mapping: ColumnMapping) -> CleanedData:
    """Run the full preprocessing chain and return cleaned transaction and monthly views."""
    report = CleaningReport(total_rows=len(frame))
    working = frame
    if mapping.filter_column and mapping.filter_values:
        working = apply_filter(frame, mapping.filter_column, list(mapping.filter_values))
        if working.empty:
            raise DataValidationError("No rows match the selected business filter values.")

    valid, invalid, date_format = prepare_transactions(working, mapping)
    report.valid_rows = len(valid)
    report.invalid_rows = len(invalid)
    report.date_formats_used = date_format
    report.potential_duplicate_rows = int(valid["_is_potential_duplicate"].sum()) if len(valid) else 0
    report.negative_revenue_rows = int((valid["revenue"] < 0).sum()) if len(valid) else 0

    if report.invalid_rows:
        report.warnings.append(f"{report.invalid_rows} row(s) were excluded because the date or revenue was unreadable or blank.")
    if report.potential_duplicate_rows:
        report.warnings.append(
            f"{report.potential_duplicate_rows} row(s) look like exact duplicates. They are flagged, not removed."
        )
    if report.negative_revenue_rows:
        report.warnings.append(f"{report.negative_revenue_rows} row(s) have negative revenue and were kept as recorded.")

    in_window = valid["month"].between(pd.Timestamp(config.HISTORY_START), history_index()[-1]) if len(valid) else pd.Series(dtype=bool)
    report.out_of_window_rows = int((~in_window).sum()) if len(valid) else 0
    if report.out_of_window_rows:
        report.warnings.append(
            f"{report.out_of_window_rows} row(s) fall outside the FY 2025–2026 window (Oct 2025 to Sep 2026) and were excluded."
        )
    in_window_rows = valid.loc[in_window] if len(valid) else valid
    if in_window_rows.empty:
        raise DataValidationError("No valid revenue records fall within the FY 2025–2026 window (Oct 2025 to Sep 2026).")

    monthly_observed = aggregate_monthly(in_window_rows)
    monthly = build_monthly_series(monthly_observed)
    missing = find_missing_months(monthly)
    if missing:
        report.warnings.append(f"{len(missing)} month(s) have no revenue. Choose how to handle them before forecasting.")
    if len(monthly.dropna()) < config.HISTORY_MONTHS:
        report.warnings.append("Fewer than 12 months are observed. Short-history limitations apply.")

    outliers = detect_outlier_months(monthly)
    if outliers:
        report.warnings.append(f"{len(outliers)} month(s) flagged as potential outliers. They were not removed.")

    logger.info(
        "Cleaned dataset: %d valid rows, %d invalid, %d months observed, %d missing",
        report.valid_rows,
        report.invalid_rows,
        int(monthly.notna().sum()),
        len(missing),
    )
    return CleanedData(
        transactions=valid,
        invalid_rows=invalid,
        monthly_observed=monthly_observed,
        monthly=monthly,
        missing_months=missing,
        outlier_months=outliers,
        report=report,
    )


def monthly_frequency_is_consistent(series: pd.Series) -> bool:
    """Check that a series has one entry per calendar month with no gaps in its index."""
    if not isinstance(series.index, pd.DatetimeIndex):
        return False
    expected = pd.date_range(series.index[0], series.index[-1], freq="MS")
    return len(expected) == len(series.index) and bool((series.index == expected).all())
