"""Streamlit entry point for the Revenue Forecasting dashboard.

Run with: streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.data_loader import load_dataset
from src.forecast_engine import run_forecast_pipeline
from src.preprocessing import ColumnMapping
from src.utils import RevenueForecastError, configure_logging, get_logger
from src.visualization import DASHBOARD_CSS
from views import ViewContext
from views import dashboard, data_explorer, model_performance, revenue_forecast

logger = get_logger("app")

PAGES = {
    "Dashboard": dashboard,
    "Data explorer": data_explorer,
    "Model performance": model_performance,
    "Revenue forecast": revenue_forecast,
}


@st.cache_resource
def _setup_logging() -> None:
    configure_logging()


@st.cache_data(show_spinner=False)
def _load_fixed_data() -> pd.DataFrame:
    path = config.REVENUE_DATA_PATH
    return load_dataset(path.read_bytes(), path.name)


@st.cache_data(show_spinner=False)
def _load_driver_data() -> pd.DataFrame | None:
    path = config.DRIVER_DATA_PATH
    return load_dataset(path.read_bytes(), path.name) if path.exists() else None


@st.cache_data(show_spinner="Validating models and forecasting...")
def _forecast(model_choice: str, missing_policy: str, nonnegative: bool):
    frame = _load_fixed_data()
    mapping = ColumnMapping(date_column=config.REVENUE_DATE_COLUMN, revenue_column=config.REVENUE_VALUE_COLUMN)
    return run_forecast_pipeline(frame, mapping, model_choice, missing_policy, nonnegative, _load_driver_data())


def main() -> None:
    st.set_page_config(page_title=config.APP_TITLE, layout="wide")
    _setup_logging()
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    st.title(config.APP_TITLE)

    page = st.sidebar.radio("Page", list(PAGES))

    try:
        frame = _load_fixed_data()
        result = _forecast(config.DEFAULT_FORECAST_MODEL, config.DEFAULT_MISSING_POLICY, config.NONNEGATIVE_CONSTRAINT_DEFAULT)
    except RevenueForecastError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 - keep the app responsive; details go to the log
        logger.exception("Unexpected error while generating forecast")
        st.error(f"The forecast could not be generated: {type(exc).__name__}: {exc}")
        return

    mapping = ColumnMapping(date_column=config.REVENUE_DATE_COLUMN, revenue_column=config.REVENUE_VALUE_COLUMN)
    ctx = ViewContext(
        frame=frame,
        mapping=mapping,
        result=result,
        currency=config.CURRENCY_DISPLAY_OPTIONS[0],
        unit=config.DEFAULT_DISPLAY_UNIT,
    )
    PAGES[page].render(ctx)


main()
