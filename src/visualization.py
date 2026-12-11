"""Plotly figures and the dashboard stylesheet."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

import config

_PALETTE = config.PALETTE

DASHBOARD_CSS = f"""
<style>
    .metric-card {{
        background: {_PALETTE['light']};
        border-left: 4px solid {_PALETTE['primary']};
        padding: 0.75rem 1rem;
        border-radius: 6px;
    }}
    .metric-card .label {{ color: {_PALETTE['neutral']}; font-size: 0.85rem; }}
    .metric-card .value {{ color: {_PALETTE['primary']}; font-size: 1.4rem; font-weight: 600; }}
    .note {{ color: {_PALETTE['neutral']}; font-size: 0.85rem; }}
</style>
"""


def _layout(fig: go.Figure, title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        yaxis_title=y_title,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 20, "t": 80, "b": 40},
    )
    return fig


def history_and_forecast_figure(history: pd.Series, forecast_table: pd.DataFrame, y_title: str = "Revenue") -> go.Figure:
    """Observed history, the forecast line and any available interval bands."""
    fig = go.Figure()
    observed = history.dropna()
    fig.add_trace(go.Scatter(x=observed.index, y=observed.values, name="Actual", mode="lines+markers",
                             line={"color": _PALETTE["primary"]}))
    months = forecast_table["month"]
    if {"lower_95", "upper_95"}.issubset(forecast_table.columns) and forecast_table["upper_95"].notna().any():
        fig.add_trace(go.Scatter(x=months, y=forecast_table["upper_95"], line={"width": 0},
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=months, y=forecast_table["lower_95"], fill="tonexty", line={"width": 0},
                                 fillcolor="rgba(244,177,131,0.35)", name="95% interval"))
    fig.add_trace(go.Scatter(x=months, y=forecast_table["forecast"], name="Forecast", mode="lines+markers",
                             line={"color": _PALETTE["forecast"], "dash": "dash"}))
    return _layout(fig, "Monthly revenue: actual and forecast", y_title)


def validation_mae_figure(metrics: pd.DataFrame) -> go.Figure:
    """Bar chart of validation MAE per model."""
    data = metrics.dropna(subset=["MAE"]).sort_values("MAE")
    fig = go.Figure(go.Bar(x=data["label"], y=data["MAE"], marker_color=_PALETTE["secondary"]))
    return _layout(fig, "Validation MAE by model (lower is better)", "MAE")


def quarterly_figure(quarterly: pd.DataFrame, y_title: str = "Revenue") -> go.Figure:
    """Forecast by fiscal quarter, against the previous-year reference where available."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=quarterly["quarter"], y=quarterly["forecast"], name="Forecast",
                         marker_color=_PALETTE["forecast"]))
    if quarterly["previous_year_actual"].notna().any():
        fig.add_trace(go.Bar(x=quarterly["quarter"], y=quarterly["previous_year_actual"],
                             name="Previous year (reference)", marker_color=_PALETTE["neutral"]))
    fig.update_layout(barmode="group")
    return _layout(fig, "Fiscal quarter forecast", y_title)


def scenario_figure(scenarios: pd.DataFrame, y_title: str = "Revenue") -> go.Figure:
    """Base, optimistic and pessimistic lines. Scenario bounds are assumptions, not intervals."""
    fig = go.Figure()
    styles = {
        "optimistic": (_PALETTE["positive"], "solid"),
        "base": (_PALETTE["forecast"], "dash"),
        "pessimistic": (_PALETTE["negative"], "dot"),
    }
    for name, (color, dash) in styles.items():
        fig.add_trace(go.Scatter(x=scenarios["month"], y=scenarios[name], name=name.capitalize(),
                                 mode="lines+markers", line={"color": color, "dash": dash}))
    return _layout(fig, "Scenario analysis (user-set adjustments)", y_title)
