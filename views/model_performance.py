"""Page 3: validation metrics, model ranking and failures."""

from __future__ import annotations

import streamlit as st

from src.visualization import validation_mae_figure
from views import ViewContext, no_result_message


def render(ctx: ViewContext) -> None:
    st.header("Model performance")
    if ctx.result is None:
        no_result_message(st)
        return

    result = ctx.result
    validation = result.validation
    st.markdown(
        f"Rolling-origin validation scored **{validation.folds_scored}** of {validation.folds_planned} folds "
        "(expanding training window, 3-month horizon). Lower error is better."
    )
    st.markdown(f"**Recommendation:** {result.recommendation.reason}")
    for message in validation.warnings:
        st.warning(message)

    table = validation.metrics.reset_index()
    table["recommended"] = table["model"] == result.recommendation.model_key
    st.dataframe(
        table[["label", "MAE", "RMSE", "MAPE", "WAPE", "folds", "recommended"]].rename(
            columns={"label": "Model", "MAPE": "MAPE (%)", "WAPE": "WAPE (%)", "folds": "Folds scored"}
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "MAPE and WAPE are percentages. MAPE ignores months with zero actual revenue. "
        "The previous-year value is a planning reference and is not validated."
    )
    if validation.metrics["MAE"].notna().any():
        st.plotly_chart(validation_mae_figure(validation.metrics), width="stretch")

    if not validation.failures.empty:
        with st.expander(f"Fold failures ({len(validation.failures)})"):
            st.dataframe(validation.failures, width="stretch", hide_index=True)
    if not validation.predictions.empty:
        with st.expander("Validation predictions"):
            st.dataframe(validation.predictions, width="stretch", hide_index=True)

    if result.used_model_key != result.recommendation.model_key or result.model_choice != "auto":
        st.info(f"The forecast uses {result.used_model_key}; the recommended model is {result.recommendation.model_key}.")
