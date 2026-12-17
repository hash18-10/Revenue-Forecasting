"""Central configuration for the Revenue Forecasting application.

Every tunable business or modelling parameter lives here so that no revenue
values or thresholds are hardcoded in forecasting or UI logic.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
OUTPUT_DIR: Final[Path] = PROJECT_ROOT / "outputs"
LOG_DIR: Final[Path] = PROJECT_ROOT / "logs"
APP_LOG_FILE: Final[Path] = LOG_DIR / "app.log"
SAMPLE_DATA_PATH: Final[Path] = PROJECT_ROOT / "data" / "sample_revenue.csv"
REVENUE_DATA_PATH: Final[Path] = PROJECT_ROOT / "data" / "2026_Actuals.xlsx"
REVENUE_DATE_COLUMN: Final[str] = "Months"
REVENUE_VALUE_COLUMN: Final[str] = "DELIVERED REVENUE"
# Optional operational drivers. When present, the driver-based model uses them.
DRIVER_OFFSHORE_COLUMN: Final[str] = "Headcount-Offshore"
DRIVER_ONSHORE_COLUMN: Final[str] = "Headcount-Onshore"
DRIVER_UTILIZATION_COLUMN: Final[str] = "Utilization %"
DRIVER_AVAILABLE_DAYS_COLUMN: Final[str] = "# CMR days"
# Supplementary drivers (FY2025-FY2026 actual headcount and utilization, FY2027
# planned utilization). Values here take precedence over the revenue workbook.
DRIVER_DATA_PATH: Final[Path] = PROJECT_ROOT / "data" / "drivers.csv"
# Expense columns in the revenue workbook, used for the expense and contribution forecast.
EXPENSE_SALARY_COLUMNS: Final[tuple[str, ...]] = ("Member Salaries - Offshore", "Member Salaries - Onsite")
EXPENSE_TOTAL_COLUMN: Final[str] = "Total Expenses"

APP_TITLE: Final[str] = "Revenue Forecasting Dashboard"

# ---------------------------------------------------------------------------
# Fiscal calendar: the financial year starts in October and ends in September.
# ---------------------------------------------------------------------------
FISCAL_YEAR_START_MONTH: Final[int] = 10
HISTORY_START: Final[date] = date(2025, 10, 1)
HISTORY_MONTHS: Final[int] = 12
FORECAST_START: Final[date] = date(2026, 10, 1)
FORECAST_HORIZON: Final[int] = 12
QUARTER_LABELS: Final[dict[str, str]] = {
    "Q1": "Q1 (Oct–Dec)",
    "Q2": "Q2 (Jan–Mar)",
    "Q3": "Q3 (Apr–Jun)",
    "Q4": "Q4 (Jul–Sep)",
}

# ---------------------------------------------------------------------------
# Upload and column detection
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB: Final[int] = 10
MAX_ROWS: Final[int] = 500_000
ALLOWED_EXTENSIONS: Final[tuple[str, ...]] = (".csv", ".xlsx")
DATE_FORMATS: Final[tuple[str, ...]] = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y/%m/%d",
    "%d-%b-%Y",
    "%d %b %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d/%m/%Y %H:%M:%S",
    "%b-%Y",
    "%B %Y",
    "%b %Y",
    "%Y-%m",
)
CURRENCY_CODES: Final[tuple[str, ...]] = ("INR", "USD", "EUR", "GBP", "Rs")
DATE_HINTS: Final[tuple[str, ...]] = ("date", "month", "period", "posting", "transaction")
REVENUE_HINTS: Final[tuple[str, ...]] = ("revenue", "sales", "amount", "income", "turnover")
FILTER_HINTS: Final[tuple[str, ...]] = (
    "business unit",
    "unit",
    "department",
    "dept",
    "client",
    "customer",
    "project",
    "region",
)
DETECTION_SAMPLE_SIZE: Final[int] = 200
DETECTION_MIN_RATE: Final[float] = 0.8
FILTER_MAX_UNIQUE: Final[int] = 50

# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
OUTLIER_IQR_MULTIPLIER: Final[float] = 1.5
DEFAULT_MISSING_POLICY: Final[str] = "interpolate"

# ---------------------------------------------------------------------------
# Validation and models
# ---------------------------------------------------------------------------
VALIDATION_MIN_TRAIN: Final[int] = 6
VALIDATION_HORIZON: Final[int] = 3
VALIDATION_STEP: Final[int] = 1
SHORT_HISTORY_MONTHS: Final[int] = 24
HOLT_MIN_OBSERVATIONS: Final[int] = 4
SES_MIN_OBSERVATIONS: Final[int] = 3
DRIVER_MIN_OBSERVATIONS: Final[int] = 3
# Headcount growth per month is fitted over this many recent months of actual
# headcount (FY2025 and FY2026) and applied from the latest known headcount.
# Utilization (when no plan is given) and the revenue-per-billable-day rate use
# the most recent months.
DRIVER_TREND_MONTHS: Final[int] = 24
DRIVER_RECENT_MONTHS: Final[int] = 6
# Non-salary expenses are taken as the median over this many recent months,
# which is robust to one-off accruals and reversals.
EXPENSE_OTHER_MONTHS: Final[int] = 12
HOLT_MIN_RESIDUALS_FOR_INTERVALS: Final[int] = 10
HOLT_SIMULATION_REPETITIONS: Final[int] = 1000
ARIMA_MIN_OBSERVATIONS: Final[int] = 6
ARIMA_ORDER_CANDIDATES: Final[tuple[tuple[int, int, int], ...]] = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 0),
    (0, 1, 1),
    (1, 1, 0),
    (1, 1, 1),
)
ADF_MIN_OBSERVATIONS: Final[int] = 20
ADF_SIGNIFICANCE: Final[float] = 0.05
INTERVAL_LEVELS: Final[tuple[float, ...]] = (0.80, 0.95)
RANDOM_SEED: Final[int] = 42
MIN_IMPROVEMENT_OVER_BASELINE: Final[float] = 0.05
# Models evaluated in rolling-origin validation. The previous-year value is a
# planning reference only: one financial year cannot be back-tested.
MODEL_KEYS: Final[tuple[str, ...]] = (
    "ses",
    "holt_standard",
    "holt_damped",
    "arima",
    "naive",
    "mean",
    "driver",
)
MODEL_LABELS: Final[dict[str, str]] = {
    "ses": "Simple exponential smoothing (level only)",
    "holt_standard": "Holt's linear trend",
    "holt_damped": "Damped trend (Holt)",
    "arima": "ARIMA",
    "naive": "Naive (last observed)",
    "mean": "Historical mean",
    "driver": "Driver-based (headcount × utilization × available days × rate)",
    "previous_year": "Previous year (planning reference)",
}
MODEL_COMPLEXITY: Final[dict[str, int]] = {
    "naive": 0,
    "mean": 0,
    "ses": 1,
    "holt_standard": 1,
    "holt_damped": 1,
    "arima": 2,
    "driver": 1,
}
BASELINE_MODEL_KEYS: Final[tuple[str, ...]] = ("naive", "mean")
FALLBACK_MODEL_KEY: Final[str] = "naive"
AUTO_MODEL_LABEL: Final[str] = "Auto (recommended)"
# Models Auto may choose from. Holt trend models stay selectable manually but are
# excluded here because they extrapolate the early-year rise on short histories.
AUTO_CANDIDATE_KEYS: Final[tuple[str, ...]] = ("ses", "naive", "mean", "arima", "driver")
DEFAULT_FORECAST_MODEL: Final[str] = "driver"
# Optional business constraint. Off by default because revenue may legitimately
# be negative (for example, after credit notes); enable it in the sidebar.
NONNEGATIVE_CONSTRAINT_DEFAULT: Final[bool] = False

MISSING_POLICY_OPTIONS: Final[dict[str, str]] = {
    "interpolate": "Linear interpolation (flagged as imputed)",
    "forward_fill": "Carry last observed value forward (flagged as imputed)",
    "explicit_zero": "Treat missing months as zero (explicit choice)",
    "stop": "Stop until missing months are resolved",
}
CURRENCY_DISPLAY_OPTIONS: Final[tuple[str, ...]] = ("Not specified", "INR", "USD", "EUR", "GBP")

# ---------------------------------------------------------------------------
# Display and scenarios
# ---------------------------------------------------------------------------
DISPLAY_UNITS: Final[dict[str, float]] = {
    "Actual": 1.0,
    "Thousands": 1e3,
    "Millions": 1e6,
    "Lakhs": 1e5,
    "Crores": 1e7,
}
DEFAULT_DISPLAY_UNIT: Final[str] = "Actual"
SCENARIO_DEFAULT_UPLIFT_PCT: Final[float] = 10.0
SCENARIO_MAX_UPLIFT_PCT: Final[float] = 100.0
SCENARIO_DEFAULT_REDUCTION_PCT: Final[float] = 10.0
SCENARIO_MAX_REDUCTION_PCT: Final[float] = 100.0

PALETTE: Final[dict[str, str]] = {
    "primary": "#1F4E79",
    "secondary": "#2E75B6",
    "forecast": "#ED7D31",
    "positive": "#70AD47",
    "negative": "#C00000",
    "neutral": "#7F7F7F",
    "band": "#F4B183",
    "light": "#DDEBF7",
}

EXCEL_SHEET_NAMES: Final[tuple[str, ...]] = (
    "Executive Summary",
    "Historical Revenue",
    "Monthly Forecast",
    "Quarterly Forecast",
    "Model Performance",
    "Scenario Analysis",
    "Forecast Assumptions",
)
EXCEL_EXPENSE_SHEET_NAME: Final[str] = "Expense Forecast"
