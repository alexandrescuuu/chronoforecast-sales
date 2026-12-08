# ChronoForecast Sales

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Forecasting](https://img.shields.io/badge/Forecasting-HistGradientBoosting-FF8C00?style=for-the-badge&logo=scikitlearn&logoColor=white)
![TimeSeries](https://img.shields.io/badge/Time_Series-Temporal_Analytics-6C63FF?style=for-the-badge&logo=googleanalytics&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-Pytest-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)

A time-series retail demand and revenue forecasting engine built with `HistGradientBoostingRegressor`. Uses leak-free lag features, rolling statistics, cyclical Fourier calendar encodings, walk-forward backtesting, and recursive multi-step forecasting.

---

## Key Features

- **Leak-Free Temporal Feature Engineering:** Extracts `t-1`, `t-7`, `t-14`, and `t-28` lags alongside 7-day and 28-day rolling means and standard deviations.
- **Cyclical Calendar Encodings:** Encodes day-of-week and day-of-year periodicity via continuous `sin`/`cos` projections alongside promotional campaign flags.
- **Walk-Forward Validation vs. Seasonal Naive Baseline:** Benchmarks out-of-sample `MAE`, `RMSE`, and `MAPE` against a `t-7` seasonal naive baseline before generating 14-day recursive forecasts.

---

## Forecasting Pipeline

    Historical Daily Revenue (730 Days)
                    │
                    ▼
       Temporal Feature Matrix (Lags, Rolling Stats, Sin/Cos Calendar, Promos)
                    │
                    ├──► Walk-Forward Backtest (Last 60 Days) ──► MAE / RMSE / MAPE vs. Naive
                    └──► Full Refit & Recursive Loop ──────────► 14-Day Demand Forecast

---

## Project Structure

    chronoforecast-sales/
    ├── src/
    │   ├── __init__.py
    │   ├── forecaster.py       # Feature builder, walk-forward evaluator & recursive forecaster
    │   └── cli.py              # Rich terminal backtest summary & 14-day forecast table
    ├── tests/
    │   └── test_forecaster.py  # Pytest suite verifying baseline outperformance & horizon output
    ├── requirements.txt
    └── README.md


