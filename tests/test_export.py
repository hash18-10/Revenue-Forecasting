"""Forecast pipeline output and Excel/CSV exports, run on the bundled sample."""

from __future__ import annotations

import io

import openpyxl
import pandas as pd
import pytest

import config
from src.data_loader import load_dataset
from src.export import build_excel_report, build_forecast_csv
from src.forecast_engine import AUTO_CHOICE, run_forecast_pipeline
from src.preprocessing import ColumnMapping
from src.scenario_analysis import build_scenarios


@pytest.fixture(scope="module")
def result():
    frame = load_dataset(config.SAMPLE_DATA_PATH.read_bytes(), config.SAMPLE_DATA_PATH.name)
    mapping = ColumnMapping(date_column="Date", revenue_column="Revenue")
    return run_forecast_pipeline(frame, mapping, AUTO_CHOICE)


def test_forecast_covers_twelve_future_months(result):
    assert len(result.forecast_table) == 12
    assert result.forecast_table["month"].iloc[0] == pd.Timestamp("2026-10-01")
    assert result.recommendation.model_key in config.MODEL_KEYS


def test_excel_report_contains_the_configured_sheets(result):
    scenarios = build_scenarios(result.forecast_table, 10.0, 10.0)
    workbook = openpyxl.load_workbook(io.BytesIO(build_excel_report(result, scenarios)))
    assert workbook.sheetnames == list(config.EXCEL_SHEET_NAMES)


def test_csv_export_has_one_row_per_forecast_month(result):
    text = build_forecast_csv(result.forecast_table).decode("utf-8")
    assert len(pd.read_csv(io.StringIO(text))) == 12
