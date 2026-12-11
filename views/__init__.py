"""Dashboard page views shared by the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from src.forecast_engine import PipelineResult
from src.preprocessing import ColumnMapping
from src.utils import display_unit_label


@dataclass
class ViewContext:
    """Everything a page needs. ``result`` is None until a forecast has been generated."""

    frame: pd.DataFrame | None
    mapping: ColumnMapping | None
    result: PipelineResult | None
    currency: str
    unit: str

    @property
    def divisor(self) -> float:
        return config.DISPLAY_UNITS.get(self.unit, 1.0)

    @property
    def unit_label(self) -> str:
        return display_unit_label(self.unit, self.currency)


def scale(values: pd.Series | pd.DataFrame, divisor: float):
    """Scale monetary values for display only; underlying data is never modified."""
    return values / divisor if divisor != 1.0 else values


def no_result_message(st) -> None:
    st.info("Upload a file or tick 'Use sample dataset' in the sidebar, then click Generate forecast.")
