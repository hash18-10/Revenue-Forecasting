"""Shared helpers: exceptions, logging, formatting, fiscal calendar and growth maths.

Logs record only operational metadata (row counts, model names, durations).
Revenue values are never written to the log file.
"""

from __future__ import annotations

import logging
import math
from logging.handlers import RotatingFileHandler
from pathlib import Path, PurePath

import pandas as pd

import config

_LOGGER_NAME = "revenue_forecasting"


class RevenueForecastError(Exception):
    """Base class for errors that are safe to show to the user."""


class DataValidationError(RevenueForecastError):
    """Raised when an uploaded dataset or its column mapping is unusable."""


class ModelFitError(RevenueForecastError):
    """Raised when a forecasting model cannot be fitted or does not converge."""


def configure_logging(log_file: Path = config.APP_LOG_FILE) -> logging.Logger:
    """Configure the application logger once (file and console handlers)."""
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    file_handler = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the application logger."""
    configure_logging()
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")


def validate_upload(filename: str, size_bytes: int) -> None:
    """Check the file extension and size before any parsing takes place."""
    suffix = PurePath(filename).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(config.ALLOWED_EXTENSIONS)
        raise DataValidationError(f"Unsupported file type '{suffix or 'none'}'. Upload one of: {allowed}.")
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise DataValidationError(f"File is larger than the {config.MAX_UPLOAD_MB} MB limit.")
    if size_bytes == 0:
        raise DataValidationError("The uploaded file is empty.")


def fiscal_quarter(month: int) -> str:
    """Return the fiscal quarter code (Q1..Q4) for a calendar month number."""
    if not 1 <= month <= 12:
        raise ValueError(f"Month must be between 1 and 12, got {month}.")
    fiscal_month_index = (month - config.FISCAL_YEAR_START_MONTH) % 12
    return f"Q{fiscal_month_index // 3 + 1}"


def fiscal_quarter_label(month: int) -> str:
    """Return the display label for the fiscal quarter of a calendar month."""
    return config.QUARTER_LABELS[fiscal_quarter(month)]


def safe_growth_pct(current: float | None, previous: float | None) -> float | None:
    """Return growth in percent, or None when the base is missing or zero."""
    if current is None or previous is None:
        return None
    if pd.isna(current) or pd.isna(previous) or previous == 0:
        return None
    return float((current - previous) / abs(previous) * 100.0)


def format_amount(value: float | None, divisor: float = 1.0, decimals: int = 0) -> str:
    """Format a monetary value after dividing by the chosen display unit."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value / divisor:,.{decimals}f}"


def format_pct(value: float | None, decimals: int = 1) -> str:
    """Format a percentage value, showing n/a when it is undefined."""
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:+.{decimals}f}%"


def display_unit_label(unit: str, currency: str) -> str:
    """Describe the amount scale shown in headings, for example 'INR, Lakhs'."""
    has_currency = bool(currency) and currency != "Not specified"
    if unit == "Actual":
        return currency if has_currency else "actual units"
    return f"{currency}, {unit}" if has_currency else f"{unit} (no currency specified)"
