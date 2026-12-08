from src.forecaster import SalesForecaster, generate_sales_series

def test_walk_forward_beats_naive_baseline():
    series = generate_sales_series(n_days=500, seed=42)
    forecaster = SalesForecaster()
    metrics = forecaster.fit_and_evaluate(series, test_days=45)

    assert metrics["mape_pct"] < metrics["seasonal_naive_mape_pct"]
    assert metrics["mape_pct"] < 8.0

    horizon = forecaster.forecast_horizon(series, horizon_days=7)
    assert len(horizon) == 7
    assert all(day["predicted_revenue"] > 0 for day in horizon)
