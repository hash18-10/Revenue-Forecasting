"""Read uploaded revenue files, parse dates and currency values, and detect columns.

No column names or Excel layout are assumed: every candidate is scored from the
data itself, and the user can override any detected mapping in the UI.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

import numpy as np
import pandas as pd

import config
from src.utils import DataValidationError, get_logger, validate_upload

logger = get_logger("data_loader")

_CURRENCY_PATTERN = re.compile(
    r"(" + "|".join(re.escape(code) for code in config.CURRENCY_CODES) + r"|[$€£₹¥])",
    re.IGNORECASE,
)
_PARENTHESES_NEGATIVE = re.compile(r"^\((.*)\)$")
_NULL_TOKENS = {"", "-", "--", "nan", "none", "null", "n/a", "na"}
_EXCEL_EPOCH = "1899-12-30"


@dataclass(frozen=True)
class ColumnDetection:
    """Ranked column candidates for the date, revenue and filter roles."""

    date_candidates: tuple[str, ...]
    revenue_candidates: tuple[str, ...]
    filter_candidates: tuple[str, ...]


def list_excel_sheets(content: bytes) -> list[str]:
    """Return the sheet names of an Excel workbook."""
    try:
        with pd.ExcelFile(BytesIO(content), engine="openpyxl") as workbook:
            return list(workbook.sheet_names)
    except Exception as exc:  # noqa: BLE001 - openpyxl raises several error types
        logger.warning("Excel workbook could not be opened: %s", type(exc).__name__)
        raise DataValidationError("The Excel file could not be opened. Check that it is a valid .xlsx file.") from exc


def load_dataset(content: bytes, filename: str, sheet_name: str | None = None) -> pd.DataFrame:
    """Validate and read an uploaded CSV or Excel file into a DataFrame."""
    validate_upload(filename, len(content))
    suffix = PurePath(filename).suffix.lower()
    try:
        if suffix == ".csv":
            frame = _read_csv(content)
        else:
            frame = pd.read_excel(BytesIO(content), sheet_name=sheet_name or 0, engine="openpyxl")
    except DataValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser errors vary by format
        logger.warning("File could not be parsed: %s", type(exc).__name__)
        raise DataValidationError("The file could not be parsed. Check the format and sheet selection.") from exc
    return _validate_frame(frame)


def _read_csv(content: bytes) -> pd.DataFrame:
    """Read CSV bytes, trying common encodings and separators."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            frame = pd.read_csv(BytesIO(content), sep=None, engine="python", encoding=encoding)
            if frame.shape[1] > 1:
                return frame
            # A single column usually means the separator was not detected.
            frame = pd.read_csv(BytesIO(content), sep=";", encoding=encoding)
            return frame if frame.shape[1] > 1 else frame.iloc[:, :1]
        except UnicodeDecodeError:
            continue
    raise DataValidationError("The CSV file encoding is not supported. Save it as UTF-8 and retry.")


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply structural checks shared by CSV and Excel input."""
    frame = frame.dropna(how="all").reset_index(drop=True)
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise DataValidationError("The selected sheet contains no data rows.")
    if len(frame) > config.MAX_ROWS:
        raise DataValidationError(f"The dataset has more than {config.MAX_ROWS:,} rows.")
    if frame.shape[1] < 2:
        raise DataValidationError("The dataset needs at least a date column and a revenue column.")
    logger.info("Dataset loaded: %d rows, %d columns", len(frame), frame.shape[1])
    return frame


def parse_revenue_value(value: object) -> float:
    """Convert one revenue cell (number or currency-formatted text) to a float.

    Accepts currency codes and symbols, thousands separators, and accounting
    negatives written as (1,000). Returns NaN for blank or unreadable values.
    """
    if value is None:
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if text.lower() in _NULL_TOKENS:
        return math.nan
    negative = False
    parenthesised = _PARENTHESES_NEGATIVE.match(text)
    if parenthesised:
        negative = True
        text = parenthesised.group(1)
    text = _CURRENCY_PATTERN.sub("", text)
    text = re.sub(r"[\s,\u00a0]", "", text)
    try:
        number = float(text)
    except ValueError:
        return math.nan
    return -number if negative else number


def parse_revenue(series: pd.Series) -> pd.Series:
    """Convert a revenue column to float, preserving NaN for unreadable cells."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.map(parse_revenue_value).astype(float)


def parse_dates(series: pd.Series) -> tuple[pd.Series, str]:
    """Parse a date column, trying the configured formats and keeping the best match.

    Returns the parsed timestamps and a label describing how they were parsed.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce"), "native dates"
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        plausible = numeric.between(20_000, 80_000)
        if plausible.any() and plausible.sum() >= numeric.notna().sum() * config.DETECTION_MIN_RATE:
            serial = pd.to_datetime(numeric, unit="D", origin=_EXCEL_EPOCH, errors="coerce")
            return serial.where(plausible), "Excel serial dates"
        return pd.Series(pd.NaT, index=series.index), "unrecognised numbers"

    text = series.astype("string").str.strip()
    present = text.notna() & (text != "")
    best_parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    best_rate = -1.0
    best_label = "none"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for fmt in config.DATE_FORMATS:
            parsed = pd.to_datetime(text, format=fmt, errors="coerce")
            rate = parsed[present].notna().mean() if present.any() else 0.0
            if rate > best_rate:
                best_parsed, best_rate, best_label = parsed, rate, fmt
            if best_rate == 1.0:
                break
        if best_rate < 1.0:
            # Fall back to per-value inference for formats not in the configured list.
            inferred = pd.to_datetime(text, format="mixed", errors="coerce", dayfirst=True)
            fallback_rate = inferred[present].notna().mean() if present.any() else 0.0
            if fallback_rate > best_rate:
                best_parsed, best_rate, best_label = inferred, fallback_rate, "mixed formats"
    return best_parsed, best_label


def detect_columns(frame: pd.DataFrame) -> ColumnDetection:
    """Rank candidate date, revenue and filter columns from a sample of rows."""
    sample = frame.head(config.DETECTION_SAMPLE_SIZE)
    date_scores: dict[str, float] = {}
    revenue_scores: dict[str, float] = {}
    filter_scores: dict[str, float] = {}

    for column in frame.columns:
        values = sample[column]
        name = column.lower()
        non_null = values.dropna()
        if non_null.empty:
            continue

        parsed, _ = parse_dates(values)
        date_rate = parsed.notna().sum() / len(non_null)
        revenue_rate = parse_revenue(values).notna().sum() / len(non_null)

        date_ok = date_rate >= config.DETECTION_MIN_RATE
        revenue_ok = revenue_rate >= config.DETECTION_MIN_RATE
        date_hint = _hint_bonus(name, config.DATE_HINTS)
        revenue_hint = _hint_bonus(name, config.REVENUE_HINTS)
        # The lenient date fallback can read numbers such as "459,000" as dates,
        # so revenue parsing decides unless the name clearly says date.
        is_date = date_ok and (not revenue_ok or date_hint > revenue_hint)
        is_revenue = revenue_ok and not is_date
        if is_date:
            date_scores[column] = date_rate + date_hint
        elif is_revenue:
            revenue_scores[column] = revenue_rate + revenue_hint

        unique_count = non_null.astype(str).nunique()
        is_date_or_revenue = column in date_scores or column in revenue_scores
        if 2 <= unique_count <= config.FILTER_MAX_UNIQUE and not is_date_or_revenue:
            filter_scores[column] = _hint_bonus(name, config.FILTER_HINTS) + 1.0 / unique_count

    return ColumnDetection(
        date_candidates=_ranked(date_scores),
        revenue_candidates=_ranked(revenue_scores),
        filter_candidates=_ranked(filter_scores),
    )


def _hint_bonus(name: str, hints: tuple[str, ...]) -> float:
    """Give a bonus when a column name contains one of the configured hints."""
    return 1.0 if any(hint in name for hint in hints) else 0.0


def _ranked(scores: dict[str, float]) -> tuple[str, ...]:
    """Return column names sorted by descending score."""
    return tuple(sorted(scores, key=lambda column: scores[column], reverse=True))


def filter_options(frame: pd.DataFrame, column: str) -> list[str]:
    """Return the sorted distinct, non-blank values of a filter column."""
    values = frame[column].dropna().astype(str).str.strip()
    return sorted(value for value in values.unique() if value)


def apply_filter(frame: pd.DataFrame, column: str, values: list[str]) -> pd.DataFrame:
    """Keep only rows whose filter column matches one of the selected values."""
    selected = {str(value) for value in values}
    return frame[frame[column].astype(str).str.strip().isin(selected)]
