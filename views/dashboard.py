"""Page 1: executive dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.utils import format_amount, format_pct
from src.visualization import history_and_forecast_figure, quarterly_figure
from views import ViewContext, no_result_message, scale


def _card(column, label: str, value: str) -> None:
    column.markdown(
        f'<div class="metric-card"><div class="label">{label}</div><div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _continuation_table(ctx: ViewContext, result) -> pd.DataFrame:
    """Oct 2025 to Sep 2027 in the source file's layout: actuals where recorded, forecast otherwise."""
    raw = ctx.frame[[ctx.mapping.date_column, ctx.mapping.revenue_column]].copy()
    raw[ctx.mapping.date_column] = pd.to_datetime(raw[ctx.mapping.date_column], errors="coerce")
    raw[ctx.mapping.revenue_column] = pd.to_numeric(raw[ctx.mapping.revenue_column], errors="coerce")
    actuals = raw.dropna().groupby(ctx.mapping.date_column)[ctx.mapping.revenue_column].sum()
    forecast = result.forecast_table.set_index("month")["forecast"]

    expense_actuals = pd.Series(dtype=float)
    if config.EXPENSE_TOTAL_COLUMN in ctx.frame.columns:
        exp = ctx.frame[[ctx.mapping.date_column, config.EXPENSE_TOTAL_COLUMN]].copy()
        exp[ctx.mapping.date_column] = pd.to_datetime(exp[ctx.mapping.date_column], errors="coerce")
        exp[config.EXPENSE_TOTAL_COLUMN] = pd.to_numeric(exp[config.EXPENSE_TOTAL_COLUMN], errors="coerce")
        expense_actuals = exp.dropna().groupby(ctx.mapping.date_column)[config.EXPENSE_TOTAL_COLUMN].sum()
    expense_forecast = (
        result.expense_table.set_index("month")["total_expenses"] if result.expense_table is not None else pd.Series(dtype=float)
    )

    rows = []
    for month in pd.date_range(config.HISTORY_START, periods=24, freq="MS"):
        if month in actuals.index:
            row = {"Months": month, "DELIVERED REVENUE": actuals[month], "Type": "Actual",
                   "TOTAL EXPENSES": expense_actuals.get(month, float("nan"))}
        elif month in forecast.index:
            row = {"Months": month, "DELIVERED REVENUE": forecast[month], "Type": "Forecast",
                   "TOTAL EXPENSES": expense_forecast.get(month, float("nan"))}
        else:
            continue
        row["CONTRIBUTION"] = row["DELIVERED REVENUE"] - row["TOTAL EXPENSES"]
        rows.append(row)
    table = pd.DataFrame(rows)[["Months", "DELIVERED REVENUE", "TOTAL EXPENSES", "CONTRIBUTION", "Type"]]
    table["Months"] = table["Months"].dt.strftime("%b %Y")
    money = {column: "{:,.2f}" for column in ("DELIVERED REVENUE", "TOTAL EXPENSES", "CONTRIBUTION")}
    return table.style.format(money, na_rep="")


def render(ctx: ViewContext) -> None:
    st.header("Executive dashboard")
    if ctx.result is None:
        no_result_message(st)
        return

    result = ctx.result
    annual = result.annual_summary
    d = ctx.divisor
    cards = st.columns(3)
    _card(cards[0], "Observed history (Oct 2025 to Sep 2026)", format_amount(annual["history_total"], d))
    _card(cards[1], "Forecast (Oct 2026 to Sep 2027)", format_amount(annual["forecast_total"], d))
    _card(cards[2], "Growth vs previous year", format_pct(annual["growth_pct"]))

    st.caption(f"Amounts in {ctx.unit_label}. Forecast accuracy is shown on the Model performance page.")
    if result.fallback_message:
        st.warning(result.fallback_message)
    for message in result.validation.warnings:
        st.warning(message)
    if result.negative_values_clipped:
        st.info(f"{result.negative_values_clipped} negative forecast value(s) were set to zero by the nonnegative constraint.")

    st.subheader("Monthly revenue, expenses and contribution: FY2026 actuals and FY2027 forecast")
    st.dataframe(_continuation_table(ctx, result), width="stretch", hide_index=True)

    forecast_view = result.forecast_table.copy()
    value_cols = [c for c in forecast_view.columns if c.startswith(("forecast", "lower_", "upper_", "previous_year"))]
    for col in value_cols:
        forecast_view[col] = scale(forecast_view[col], d)
    history_view = scale(result.history, d)

    st.plotly_chart(history_and_forecast_figure(history_view, forecast_view, ctx.unit_label), width="stretch")
    quarterly_view = result.quarterly_table.copy()
    for col in ("forecast", "previous_year_actual"):
        quarterly_view[col] = scale(quarterly_view[col], d)
    st.plotly_chart(quarterly_figure(quarterly_view, ctx.unit_label), width="stretch")
