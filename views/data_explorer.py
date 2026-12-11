"""Page 2: data explorer, showing what was read, cleaned and excluded."""

from __future__ import annotations

import streamlit as st

import config
from views import ViewContext, no_result_message


def render(ctx: ViewContext) -> None:
    st.header("Data explorer")
    if ctx.frame is None:
        no_result_message(st)
        return

    st.subheader("Source preview")
    st.caption(f"{len(ctx.frame):,} rows and {ctx.frame.shape[1]} columns after loading.")
    st.dataframe(ctx.frame.head(200), width="stretch")

    if ctx.mapping is not None:
        st.subheader("Column mapping")
        st.write(
            {
                "Date column": ctx.mapping.date_column,
                "Revenue column": ctx.mapping.revenue_column,
                "Filter column": ctx.mapping.filter_column or "None",
                "Filter values": ", ".join(ctx.mapping.filter_values) or "All",
            }
        )

    if ctx.result is None:
        st.info("Generate a forecast to see cleaning results and monthly history.")
        return

    cleaned = ctx.result.cleaned
    report = cleaned.report
    st.subheader("Cleaning report")
    cols = st.columns(4)
    cols[0].metric("Rows read", f"{report.total_rows:,}")
    cols[1].metric("Valid rows", f"{report.valid_rows:,}")
    cols[2].metric("Excluded rows", f"{report.invalid_rows:,}")
    cols[3].metric("Potential duplicates", f"{report.potential_duplicate_rows:,}")
    for message in report.warnings:
        st.warning(message)
    if report.out_of_window_rows:
        st.info(f"{report.out_of_window_rows} row(s) fell outside the Oct 2025 to Sep 2026 window and were not used.")
    if report.negative_revenue_rows:
        st.info(f"{report.negative_revenue_rows} row(s) had negative revenue and were kept as recorded.")

    if not cleaned.invalid_rows.empty:
        with st.expander(f"Excluded rows ({len(cleaned.invalid_rows)})"):
            st.dataframe(cleaned.invalid_rows, width="stretch")

    st.subheader("Monthly history (fiscal year Oct to Sep)")
    monthly = ctx.result.history.rename("Revenue").to_frame()
    missing_set = set(cleaned.missing_months)
    monthly["Status"] = ["Missing" if m in missing_set else "Observed" for m in monthly.index]
    st.dataframe(monthly, width="stretch")
    if cleaned.missing_months:
        st.warning(
            "Missing months: " + ", ".join(m.strftime("%b %Y") for m in cleaned.missing_months)
            + f". Handling: {config.MISSING_POLICY_OPTIONS.get(ctx.result.missing_policy, ctx.result.missing_policy)}."
        )
    if cleaned.outlier_months:
        st.info("Outlier months flagged by the IQR rule (kept in the data): "
                + ", ".join(m.strftime("%b %Y") for m in cleaned.outlier_months))
