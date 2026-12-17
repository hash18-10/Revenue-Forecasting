# Revenue Forecasting Dashboard

A Streamlit app that forecasts monthly revenue for the next fiscal year from a
history of monthly revenue. It runs offline, does not fabricate accuracy or
intervals, and does not hardcode any revenue figures.

- **Fiscal year:** October to September. History is Oct 2025 to Sep 2026; the forecast is Oct 2026 to Sep 2027.
- **Models:** a driver-based model (headcount, utilization, available days and rate), Holt's linear trend, damped Holt, ARIMA (AICc selection), and naive and mean baselines.
- **Validation:** rolling-origin (expanding window) with MAE, RMSE, MAPE and WAPE.
- **Output:** dashboard, scenario analysis, and Excel (seven sheets, plus an expense forecast sheet when expense data is present) and CSV export.

## Project layout

```
app.py                     Streamlit entry point (sidebar, session state, page routing)
config.py                  All tunable settings, model keys, labels and palette
views/                     Dashboard, Data explorer, Model performance, Revenue forecast pages
src/
  data_loader.py           File reading, column detection, revenue and date parsing
  preprocessing.py         Cleaning, monthly aggregation, missing-month policy, outliers
  forecasting/             base, holt_model, arima_model, baseline_model, driver_model, model_selector
  evaluation.py            Rolling-origin folds and error metrics
  forecast_engine.py       End-to-end pipeline and recommendation
  scenario_analysis.py     Optimistic and pessimistic scenarios
  visualization.py         Plotly figures and dashboard CSS
  export.py                Excel and CSV builders
  utils.py                 Errors, logging, upload checks, formatting helpers
data/sample_revenue.csv    Synthetic sample dataset (for demonstration only)
data/drivers.csv           FY2025-FY2026 headcount and utilization actuals, FY2027 utilization plan
tests/                     pytest suite
```

## Install and run

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```powershell
python -m pytest
```

The suite covers column detection and cleaning, model fitting and fallback,
the recommendation rule, growth with a zero denominator, rolling folds, metric
calculations, and the Excel and CSV exports (run on the bundled sample).

## Data format

- CSV or XLSX, at most 10 MB and 500,000 rows.
- One date column and one revenue column are required. An optional filter column (for example, business unit) can restrict the rows.
- Revenue may contain currency symbols, thousands separators, and parentheses for negatives.
- Dates are parsed with common formats first. Ambiguous dates default to **day first**.
- The columns are detected automatically and can be changed in the sidebar.
- **Optional drivers:** if the file also has `Headcount-Offshore`, `Headcount-Onshore`, `Utilization %` (as a fraction) and `# CMR days` (available days, including planned days for future months), the driver-based model is used. Driver columns are ignored when a business filter is applied, because they are not split by filter.

## Methods

**Holt's linear trend and damped Holt.** Exponential smoothing with level and
trend (the damped variant also damps the trend). Parameters are fitted by
statsmodels. Prediction intervals come from simulated paths with bootstrapped
residuals, at 80% and 95% levels.

**Driver-based.** Revenue = available days × utilization × headcount × revenue
per billable person-day. Total headcount (offshore plus onshore) grows at its
linear-trend rate over the last 24 months of actual headcount (FY2025 and
FY2026, from `data/drivers.csv`), starting from the latest known headcount
(Oct 2026). Utilization uses the FY2027 plan in `data/drivers.csv`; months
without a plan use the average of the last 6 months. The rate is fitted on the
last 6 months. Available days come from the plan in the workbook. During
rolling validation only drivers up to each fold's training end are used.
Offshore and onshore rates are not estimated separately because onshore
headcount is too small to identify a separate rate. No prediction intervals
are produced.

**Expenses and contribution.** Salary cost = salary cost per head (average of
the last 6 months) × forecast headcount. Other expenses (other direct costs
and SG&A) = median of the last 12 months, so one-off accruals and reversals
(for example Mar and Apr 2026) do not drive the forecast. Contribution =
revenue forecast − total expenses. Shown on the dashboard and Revenue forecast
pages and in the `Expense Forecast` Excel sheet.

**ARIMA.** A small grid of orders is fitted. The lowest AICc among converged
candidates is selected. The ADF test decides whether first differencing is
needed. With fewer than 20 observations the ADF test is skipped and d=0 is used.
If no candidate converges, the model fails and the app falls back to the naive
baseline with a message. ARIMA intervals come from the fitted model.

**Baselines.** Naive (repeat the last value) and mean (repeat the historical
mean). Neither provides intervals; the app shows "not available" for them. The
previous-year value is shown as a planning reference only and is not validated.

**Validation.** Expanding-window rolling-origin validation with a minimum
training length of 6 months, a 3-month horizon and a 1-month step. A fold counts
only if every model succeeded, so all models are compared on the same periods.
MAPE ignores months with zero actual revenue; WAPE is the sum of absolute errors
divided by the sum of absolute actuals.

**Recommendation.** Models are ranked by MAE, then complexity, then RMSE. The
best baseline is the reference. A complex model is recommended only if its MAE
is at least **5% lower** than the reference and its RMSE is not worse. Otherwise
the baseline is recommended, and the reason is shown in the app.

**Scenarios.** Optimistic = forecast × (1 + uplift %); pessimistic = forecast ×
(1 − reduction %). These are user assumptions, not statistical intervals.
Quarterly intervals are not summed, because summing monthly bounds is not a valid
interval for the total.

## Assumptions

- Minimum training length: 6 months. Validation horizon: 3 months. Step: 1 month.
- Recommendation threshold: 5% MAE improvement over the best baseline.
- Default missing-month policy: **interpolate** (flagged in the app). Imputation applies to training data only.
- Nonnegative constraint: off by default. The clipped count is reported when it is on.
- Currency: "Not specified" by default.
- Ambiguous dates are read as day first.

## Limitations

- Twelve months of history is a short series. Model comparisons carry wide uncertainty, and the validation folds are few.
- Validation metrics describe past accuracy only; they do not guarantee future accuracy.
- Scenario bounds are assumptions and are not calibrated to any data.
- Logs record counts and model names, not revenue values. Logs are written to `logs/app.log`.

## Environment note

The project was built and tested with **Python 3.13**, because Python 3.11
could not be installed in the build environment. Pinned dependencies in
`requirements.txt` are compatible with Python 3.11, but 3.11 has not been
tested. Re-run `python -m pytest` on 3.11 before relying on it there.
