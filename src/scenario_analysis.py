"""Scenario analysis: user-set percentage adjustments to the model forecast.

Scenario bounds are user assumptions, not statistical intervals. They are
applied to the model's point forecast and labelled as such everywhere.
"""

from __future__ import annotations

import pandas as pd

import config


def build_scenarios(
    forecast_table: pd.DataFrame,
    uplift_pct: float = config.SCENARIO_DEFAULT_UPLIFT_PCT,
    reduction_pct: float = config.SCENARIO_DEFAULT_REDUCTION_PCT,
) -> pd.DataFrame:
    """Return base, optimistic and pessimistic monthly values.

    Optimistic = forecast * (1 + uplift%); pessimistic = forecast * (1 - reduction%).
    Percentages are validated against the configured limits.
    """
    if not 0 <= uplift_pct <= config.SCENARIO_MAX_UPLIFT_PCT:
        raise ValueError(f"Uplift must be between 0 and {config.SCENARIO_MAX_UPLIFT_PCT:g}%.")
    if not 0 <= reduction_pct <= config.SCENARIO_MAX_REDUCTION_PCT:
        raise ValueError(f"Reduction must be between 0 and {config.SCENARIO_MAX_REDUCTION_PCT:g}%.")

    base = forecast_table["forecast"].astype(float)
    return pd.DataFrame(
        {
            "month": forecast_table["month"].values,
            "fiscal_quarter": forecast_table["fiscal_quarter"].values,
            "base": base.values,
            "optimistic": (base * (1 + uplift_pct / 100.0)).values,
            "pessimistic": (base * (1 - reduction_pct / 100.0)).values,
        }
    )


def scenario_totals(scenarios: pd.DataFrame) -> dict[str, float]:
    """Return annual totals for each scenario column."""
    return {name: float(scenarios[name].sum()) for name in ("base", "optimistic", "pessimistic")}
