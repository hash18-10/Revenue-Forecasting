"""Column detection, cleaning and missing-month handling."""

from __future__ import annotations

import pandas as pd

from src.data_loader import detect_columns
from src.preprocessing import ColumnMapping, clean_dataset


def _frame() -> pd.DataFrame:
    months = pd.date_range("2025-10-01", periods=12, freq="MS")
    return pd.DataFrame(
        {
            "Date": [m.strftime("%d-%b-%Y") for m in months],
            "Business Unit": ["North"] * 12,
            "Revenue": [f"{459000 + i * 1000:,}" for i in range(12)],
        }
    )


def test_detect_columns_does_not_mistake_revenue_text_for_dates():
    detection = detect_columns(_frame())
    assert detection.date_candidates[0] == "Date"
    assert detection.revenue_candidates[0] == "Revenue"


def test_clean_dataset_drops_missing_months_and_reports_them():
    frame = _frame().drop(index=[4, 5])
    cleaned = clean_dataset(frame, ColumnMapping(date_column="Date", revenue_column="Revenue"))
    assert len(cleaned.monthly) == 12
    assert len(cleaned.missing_months) == 2
    assert cleaned.monthly.isna().sum() == 2
