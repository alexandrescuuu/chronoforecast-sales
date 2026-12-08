import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

@dataclass
class DailySalesPoint:
    day: date
    promo_active: int
    revenue: float

def generate_sales_series(n_days: int = 730, seed: int = 42) -> list[DailySalesPoint]:
    """Generates 2 years of realistic retail daily revenue with trend, seasonality, and promo spikes."""
    rng = random.Random(seed)
    start = date(2024, 1, 1)
    series: list[DailySalesPoint] = []

    for i in range(n_days):
        current_day = start + timedelta(days=i)
        dow = current_day.weekday()
        doy = current_day.timetuple().tm_yday

        trend = 1200.0 + (i * 0.65)
        weekly_boost = 280.0 if dow in (4, 5) else (-90.0 if dow == 0 else 0.0)
        yearly_seasonality = 220.0 * math.sin(2.0 * math.pi * doy / 365.25)
        promo = 1 if (i % 14 in (5, 6) or rng.random() < 0.08) else 0
        promo_lift = 420.0 if promo else 0.0
        noise = rng.gauss(0.0, 65.0)

        revenue = max(250.0, round(trend + weekly_boost + yearly_seasonality + promo_lift + noise, 2))
        series.append(DailySalesPoint(day=current_day, promo_active=promo, revenue=revenue))

    return series

class SalesForecaster:
    """Gradient Boosting time-series forecaster with lag, rolling, and cyclical calendar features."""

    HISTORY_WINDOW = 28

    def __init__(self):
        self.model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        )
        self._is_fitted = False

    @staticmethod
    def _build_feature_row(day: date, promo: int, history: list[float]) -> list[float]:
        dow = day.weekday()
        doy = day.timetuple().tm_yday
        last_7 = history[-7:]
        last_28 = history[-28:]

        return [
            float(promo),
            1.0 if dow >= 5 else 0.0,
            math.sin(2.0 * math.pi * dow / 7.0),
            math.cos(2.0 * math.pi * dow / 7.0),
            math.sin(2.0 * math.pi * doy / 365.25),
            math.cos(2.0 * math.pi * doy / 365.25),
            history[-1],                        # lag_1
            history[-7],                        # lag_7 (same weekday last week)
            history[-14],                       # lag_14
            history[-28],                       # lag_28
            float(np.mean(last_7)),             # rolling_mean_7
            float(np.std(last_7)),              # rolling_std_7
            float(np.mean(last_28)),            # rolling_mean_28
        ]

    def _create_supervised_dataset(self, series: list[DailySalesPoint]) -> tuple[np.ndarray, np.ndarray]:
        X_rows: list[list[float]] = []
        y_rows: list[float] = []
        revenues = [p.revenue for p in series]

        for idx in range(self.HISTORY_WINDOW, len(series)):
            hist = revenues[:idx]
            point = series[idx]
            X_rows.append(self._build_feature_row(point.day, point.promo_active, hist))
            y_rows.append(point.revenue)

        return np.array(X_rows, dtype=float), np.array(y_rows, dtype=float)

    def fit_and_evaluate(self, series: list[DailySalesPoint], test_days: int = 60) -> dict:
        X, y = self._create_supervised_dataset(series)
        split_idx = len(X) - test_days

        X_train, y_train = X[:split_idx], y[:split_idx]
        X_test, y_test = X[split_idx:], y[split_idx:]

        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)

        # Seasonal Naive baseline (lag_7 is at feature index 7)
        naive_preds = X_test[:, 7]

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        mape = float(np.mean(np.abs((y_test - preds) / np.maximum(1.0, y_test))) * 100.0)
        naive_mape = float(np.mean(np.abs((y_test - naive_preds) / np.maximum(1.0, y_test))) * 100.0)

        # Refit on full history for future recursive forecasting
        self.model.fit(X, y)
        self._is_fitted = True

        return {
            "train_samples": len(X_train),
            "test_days": test_days,
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape_pct": round(mape, 2),
            "seasonal_naive_mape_pct": round(naive_mape, 2),
        }

    def forecast_horizon(self, series: list[DailySalesPoint], horizon_days: int = 14) -> list[dict]:
        if not self._is_fitted:
            raise RuntimeError("Forecaster must be fitted before predicting future horizons.")

        history = [p.revenue for p in series]
        last_day = series[-1].day
        forecasts: list[dict] = []

        for step in range(1, horizon_days + 1):
            target_day = last_day + timedelta(days=step)
            promo = 1 if target_day.weekday() in (4, 5) and (step % 2 == 0) else 0
            row = np.array([self._build_feature_row(target_day, promo, history)], dtype=float)
            pred_rev = round(float(self.model.predict(row)[0]), 2)

            history.append(pred_rev)
            forecasts.append({
                "date": target_day.isoformat(),
                "weekday": target_day.strftime("%a"),
                "promo_planned": bool(promo),
                "predicted_revenue": pred_rev,
            })

        return forecasts
