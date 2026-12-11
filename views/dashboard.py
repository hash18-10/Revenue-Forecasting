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

    rows = []
    for month in pd.date_range(config.HISTORY_START, periods=24, freq="MS"):
        if month in actuals.index:
            rows.append({"Months": month, "DELIVERED REVENUE": actuals[month], "Type": "Actual"})
        elif month in forecast.index:
            rows.append({"Months": month, "DELIVERED REVENUE": forecast[month], "Type": "Forecast"})
    table = pd.DataFrame(rows)
    table["Months"] = table["Months"].dt.strftime("%b %Y")
    return table.style.format({"DELIVERED REVENUE": "{:,.2f}"})


def render(ctx: ViewContext) -> None:
    st.header("Executive dashboard")
    if ctx.result is None:
        no_result_message(st)
        return

    result = ctx.result
    annual = result.annual_summary
    d = ctx.divisor
    cards = st.columns(4)
    _card(cards[0], "Observed history (Oct 2025 to Sep 2026)", format_amount(annual["history_total"], d))
    _card(cards[1], "Forecast (Oct 2026 to Sep 2027)", format_amount(annual["forecast_total"], d))
    _card(cards[2], "Growth vs previous year", format_pct(annual["growth_pct"]))
    _card(cards[3], "Model used", config.MODEL_LABELS.get(result.used_model_key, result.used_model_key))

    st.caption(f"Amounts in {ctx.unit_label}. Forecast accuracy is shown on the Model performance page.")
    st.markdown(f"**Why this model:** {result.recommendation.reason}")
    if result.fallback_message:
        st.warning(result.fallback_message)
    for message in result.validation.warnings:
        st.warning(message)
    if result.negative_values_clipped:
        st.info(f"{result.negative_values_clipped} negative forecast value(s) were set to zero by the nonnegative constraint.")

    st.subheader("Monthly revenue: FY2026 actuals and FY2027 forecast")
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
