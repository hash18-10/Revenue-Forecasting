"""Expense and contribution forecast from the headcount forecast.

Salary cost = salary cost per head (recent average) x forecast headcount. Other expenses
(other direct costs and SG&A) are the median of recent months, so one-off accruals and
reversals do not drive the forecast. Contribution = revenue forecast - total expenses.
"""

from __future__ import annotations

import pandas as pd

import config
from src.data_loader import parse_dates
from src.forecasting.driver_model import forecast_headcount
from src.utils import ModelFitError


def build_expense_history(frame: pd.DataFrame, date_column: str) -> pd.DataFrame | None:
    """Monthly salary and total expenses from the workbook, or None if the columns are absent."""
    needed = (*config.EXPENSE_SALARY_COLUMNS, config.EXPENSE_TOTAL_COLUMN)
    if date_column not in frame.columns or any(column not in frame.columns for column in needed):
        return None
    months = parse_dates(frame[date_column])[0].dt.to_period("M").dt.to_timestamp()
    salaries = sum(pd.to_numeric(frame[column], errors="coerce") for column in config.EXPENSE_SALARY_COLUMNS)
    table = pd.DataFrame(
        {"salaries": salaries, "total_expenses": pd.to_numeric(frame[config.EXPENSE_TOTAL_COLUMN], errors="coerce")}
    )
    table = table.loc[months.notna()].groupby(months[months.notna()]).sum(min_count=1).dropna()
    table.index.name = "month"
    return table.sort_index()


def forecast_expenses(
    expenses: pd.DataFrame,
    drivers: pd.DataFrame,
    revenue_forecast: pd.Series,
    last_history_month: pd.Timestamp,
) -> pd.DataFrame:
    """Monthly headcount, expense and contribution forecast for the months of ``revenue_forecast``."""
    past = expenses.loc[expenses.index <= last_history_month]
    headcount = (drivers["headcount_offshore"] + drivers["headcount_onshore"].fillna(0.0)).reindex(past.index)
    recent = past.assign(headcount=headcount).dropna().iloc[-config.DRIVER_RECENT_MONTHS :]
    if recent.empty or (recent["headcount"] <= 0).any():
        raise ModelFitError("Salary cost per head could not be estimated from the recent months.")
    salary_per_head = float((recent["salaries"] / recent["headcount"]).mean())
    other = float((past["total_expenses"] - past["salaries"]).iloc[-config.EXPENSE_OTHER_MONTHS :].median())

    future_index = pd.DatetimeIndex(revenue_forecast.index)
    future_headcount = forecast_headcount(drivers, last_history_month, future_index)
    salary_cost = future_headcount * salary_per_head
    total = salary_cost + other
    revenue = revenue_forecast.astype(float)
    contribution = revenue - total
    return pd.DataFrame(
        {
            "month": future_index,
            "headcount": future_headcount.to_numpy(float),
            "revenue_forecast": revenue.to_numpy(float),
            "salary_cost": salary_cost.to_numpy(float),
            "other_expenses": other,
            "total_expenses": total.to_numpy(float),
            "contribution": contribution.to_numpy(float),
            "contribution_pct": (contribution / revenue.where(revenue != 0)).to_numpy(float) * 100,
        }
    )
