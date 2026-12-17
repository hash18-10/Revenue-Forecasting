"""Page 4: monthly forecast, scenario analysis and exports."""

from __future__ import annotations

import streamlit as st

import config
from src.export import build_excel_report, build_forecast_csv
from src.scenario_analysis import build_scenarios, scenario_totals
from src.utils import format_amount
from src.visualization import scenario_figure
from views import ViewContext, no_result_message, scale


def render(ctx: ViewContext) -> None:
    st.header("Revenue forecast")
    if ctx.result is None:
        no_result_message(st)
        return

    result = ctx.result
    d = ctx.divisor
    st.markdown(f"Amounts in {ctx.unit_label}.")
    st.caption(result.forecast.interval_note or "No prediction intervals are available for this model.")

    table = result.forecast_table.copy()
    value_cols = [c for c in table.columns if c.startswith(("forecast", "lower_", "upper_", "previous_year"))]
    display = table.copy()
    for col in value_cols:
        display[col] = scale(display[col], d)
    st.dataframe(display.round(1), width="stretch", hide_index=True)

    if result.expense_table is not None:
        st.subheader("Headcount, expenses and contribution")
        st.caption(
            "Salary cost = recent salary cost per head × forecast headcount. Other expenses = median of recent months. "
            "Contribution = revenue forecast − total expenses."
        )
        expenses = result.expense_table.copy()
        money = ["revenue_forecast", "salary_cost", "other_expenses", "total_expenses", "contribution"]
        totals = expenses[money].sum()
        cols = st.columns(3)
        cols[0].metric("Revenue forecast", format_amount(totals["revenue_forecast"], d))
        cols[1].metric("Total expenses", format_amount(totals["total_expenses"], d))
        contribution_pct = totals["contribution"] / totals["revenue_forecast"] * 100 if totals["revenue_forecast"] else float("nan")
        cols[2].metric("Contribution", format_amount(totals["contribution"], d), f"{contribution_pct:.1f}% of revenue", delta_color="off")
        expenses[money] = scale(expenses[money], d)
        expenses["month"] = expenses["month"].dt.strftime("%b %Y")
        st.dataframe(expenses.round(1), width="stretch", hide_index=True)

    st.subheader("Scenario analysis")
    st.caption("Scenario bounds are user assumptions applied to the model forecast. They are not statistical intervals.")
    left, right = st.columns(2)
    uplift = left.slider("Optimistic uplift (%)", 0.0, config.SCENARIO_MAX_UPLIFT_PCT, config.SCENARIO_DEFAULT_UPLIFT_PCT, 1.0)
    reduction = right.slider("Pessimistic reduction (%)", 0.0, config.SCENARIO_MAX_REDUCTION_PCT, config.SCENARIO_DEFAULT_REDUCTION_PCT, 1.0)

    scenarios = build_scenarios(result.forecast_table, uplift, reduction)
    scenarios_view = scenarios.copy()
    for col in ("base", "optimistic", "pessimistic"):
        scenarios_view[col] = scale(scenarios_view[col], d)
    st.plotly_chart(scenario_figure(scenarios_view, ctx.unit_label), width="stretch")
    totals = scenario_totals(scenarios)
    cols = st.columns(3)
    cols[0].metric("Pessimistic total", format_amount(totals["pessimistic"], d))
    cols[1].metric("Base total", format_amount(totals["base"], d))
    cols[2].metric("Optimistic total", format_amount(totals["optimistic"], d))

    st.subheader("Export")
    excel_bytes = build_excel_report(result, scenarios)
    left, right = st.columns(2)
    left.download_button(
        "Download Excel report (.xlsx)",
        data=excel_bytes,
        file_name="revenue_forecast_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    right.download_button(
        "Download monthly forecast (.csv)",
        data=build_forecast_csv(result.forecast_table),
        file_name="revenue_forecast_monthly.csv",
        mime="text/csv",
    )
