"""Excel and CSV exports for the forecast workbook."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import config
from src.forecast_engine import PipelineResult
from src.scenario_analysis import scenario_totals
from src.utils import fiscal_quarter

HEADER_FILL = PatternFill("solid", fgColor=config.PALETTE["primary"].lstrip("#"))
HEADER_FONT = Font(bold=True, color="FFFFFF")
AMOUNT_FORMAT = "#,##0"
PERCENT_FORMAT = "0.0"


def _summary_frame(result: PipelineResult, scenarios: pd.DataFrame) -> pd.DataFrame:
    annual = result.annual_summary
    totals = scenario_totals(scenarios)
    rows = [
        ("Model used", config.MODEL_LABELS.get(result.used_model_key, result.used_model_key)),
        ("Recommended model", config.MODEL_LABELS.get(result.recommendation.model_key, result.recommendation.model_key)),
        ("Recommendation reason", result.recommendation.reason),
        ("Observed history total", annual["history_total"]),
        ("Forecast total (Oct 2026 to Sep 2027)", annual["forecast_total"]),
        ("Forecast monthly average", annual["forecast_monthly_average"]),
        ("Growth vs previous year (%)", annual["growth_pct"]),
        ("Scenario total: optimistic", totals["optimistic"]),
        ("Scenario total: pessimistic", totals["pessimistic"]),
    ]
    return pd.DataFrame(rows, columns=["Item", "Value"])


def _history_frame(result: PipelineResult) -> pd.DataFrame:
    history = result.history
    missing = set(result.cleaned.missing_months)
    return pd.DataFrame(
        {
            "Month": history.index,
            "Fiscal Quarter": [fiscal_quarter(m.month) for m in history.index],
            "Revenue": history.values,
            "Status": ["Missing (imputed for model)" if m in missing else "Observed" for m in history.index],
        }
    )


def _performance_frame(result: PipelineResult) -> pd.DataFrame:
    metrics = result.validation.metrics.reset_index()
    metrics["recommended"] = metrics["model"] == result.recommendation.model_key
    return metrics[["label", "MAE", "RMSE", "MAPE", "WAPE", "folds", "recommended"]].rename(
        columns={"label": "Model", "MAPE": "MAPE (%)", "WAPE": "WAPE (%)", "folds": "Folds scored", "recommended": "Recommended"}
    )


def _autofit(worksheet, frame: pd.DataFrame) -> None:
    for index, column in enumerate(frame.columns, start=1):
        values = frame[column].head(200).map(str).tolist() if len(frame) else []
        width = max([len(str(column))] + [len(value) for value in values]) + 2
        worksheet.column_dimensions[get_column_letter(index)].width = min(max(width, 10), 60)


def _write_sheet(writer: pd.ExcelWriter, name: str, frame: pd.DataFrame, number_columns: tuple[str, ...] = ()) -> None:
    frame.to_excel(writer, sheet_name=name, index=False)
    worksheet = writer.sheets[name]
    for cell in worksheet[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    worksheet.freeze_panes = "A2"
    for col_index, column in enumerate(frame.columns, start=1):
        fmt = PERCENT_FORMAT if "%" in str(column) else AMOUNT_FORMAT
        if column in number_columns or pd.api.types.is_numeric_dtype(frame[column]):
            for row in worksheet.iter_rows(min_row=2, min_col=col_index, max_col=col_index):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = fmt
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            for row in worksheet.iter_rows(min_row=2, min_col=col_index, max_col=col_index):
                for cell in row:
                    cell.number_format = "mmm yyyy"
    _autofit(worksheet, frame)


def build_excel_report(result: PipelineResult, scenarios: pd.DataFrame) -> bytes:
    """Return an .xlsx workbook with the seven configured sheets, plus the expense forecast when available."""
    forecast_cols = ["month", "fiscal_quarter", "forecast", "lower_80", "upper_80", "lower_95", "upper_95",
                     "previous_year_actual", "yoy_growth_pct"]
    monthly = result.forecast_table[forecast_cols].rename(columns={
        "month": "Month", "fiscal_quarter": "Fiscal Quarter", "forecast": "Forecast",
        "lower_80": "Lower 80%", "upper_80": "Upper 80%", "lower_95": "Lower 95%", "upper_95": "Upper 95%",
        "previous_year_actual": "Previous Year (reference)", "yoy_growth_pct": "YoY Growth (%)",
    })
    quarterly = result.quarterly_table.rename(columns={
        "quarter": "Fiscal Quarter", "forecast": "Forecast", "previous_year_actual": "Previous Year (reference)",
        "yoy_growth_pct": "YoY Growth (%)",
    })
    scenario_frame = scenarios.rename(columns={
        "month": "Month", "fiscal_quarter": "Fiscal Quarter", "base": "Base", "optimistic": "Optimistic",
        "pessimistic": "Pessimistic",
    })
    assumptions = pd.DataFrame({"Assumption": result.assumptions})

    sheets = {
        config.EXCEL_SHEET_NAMES[0]: _summary_frame(result, scenarios),
        config.EXCEL_SHEET_NAMES[1]: _history_frame(result),
        config.EXCEL_SHEET_NAMES[2]: monthly,
        config.EXCEL_SHEET_NAMES[3]: quarterly,
        config.EXCEL_SHEET_NAMES[4]: _performance_frame(result),
        config.EXCEL_SHEET_NAMES[5]: scenario_frame,
        config.EXCEL_SHEET_NAMES[6]: assumptions,
    }

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            _write_sheet(writer, name, frame)
        if result.expense_table is not None:
            _write_sheet(writer, config.EXCEL_EXPENSE_SHEET_NAME, result.expense_table.rename(columns={
                "month": "Month", "headcount": "Headcount", "revenue_forecast": "Revenue Forecast",
                "salary_cost": "Salary Cost", "other_expenses": "Other Expenses", "total_expenses": "Total Expenses",
                "contribution": "Contribution", "contribution_pct": "Contribution (%)",
            }))
        summary_ws = writer.sheets[config.EXCEL_SHEET_NAMES[0]]
        summary_ws.column_dimensions["B"].width = 80
    return buffer.getvalue()


def build_forecast_csv(forecast_table: pd.DataFrame) -> bytes:
    """Return the monthly forecast as UTF-8 CSV bytes."""
    return forecast_table.to_csv(index=False).encode("utf-8")
