"""Autoregressive Fourier + Ridge forecaster and rolling-origin time-series backtester."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class FourierLagForecaster:
    """Multi-step recursive forecaster combining trend, Fourier harmonics, and lag features."""

    def __init__(
        self,
        period: int = 24,
        n_harmonics: int = 3,
        lags: tuple[int, ...] = (1, 2, 3, 24),
        alpha: float = 2.0,
    ) -> None:
        self.period = period
        self.n_harmonics = n_harmonics
        self.lags = lags
        self.model = Ridge(alpha=alpha)
        self._max_lag = max(lags)
        self._n_train = 0
        self._history: np.ndarray = np.array([], dtype=float)

    def _row_features(self, t: int, history: np.ndarray) -> np.ndarray:
        feats = [float(t) / max(1, self._n_train)]
        for k in range(1, self.n_harmonics + 1):
            angle = 2.0 * np.pi * k * t / self.period
            feats.append(float(np.sin(angle)))
            feats.append(float(np.cos(angle)))
        for lag in self.lags:
            feats.append(float(history[-lag]))
        return np.asarray(feats, dtype=float)

    def fit(self, y: np.ndarray) -> "FourierLagForecaster":
        series = np.asarray(y, dtype=float)
        self._n_train = len(series)
        self._history = series.copy()
        x_rows = []
        y_rows = []
        for t in range(self._max_lag, len(series)):
            x_rows.append(self._row_features(t, series[:t]))
            y_rows.append(series[t])
        self.model.fit(np.vstack(x_rows), np.asarray(y_rows))
        return self

    def predict(self, horizon: int) -> np.ndarray:
        buf = list(self._history)
        preds = np.empty(horizon, dtype=float)
        for step in range(horizon):
            t = self._n_train + step
            x_step = self._row_features(t, np.asarray(buf[-self._max_lag :], dtype=float)).reshape(1, -1)
            y_hat = float(self.model.predict(x_step)[0])
            preds[step] = y_hat
            buf.append(y_hat)
        return preds


def rolling_origin_backtest(
    series: np.ndarray,
    initial_train: int,
    horizon: int = 24,
    step: int = 24,
    period: int = 24,
) -> dict[str, object]:
    """Evaluate forecaster vs. seasonal naive baseline across expanding-window folds."""
    y = np.asarray(series, dtype=float)
    model_errs: list[float] = []
    naive_errs: list[float] = []
    abs_pct_errs: list[float] = []
    folds = 0

    for origin in range(initial_train, len(y) - horizon + 1, step):
        folds += 1
        train = y[:origin]
        test = y[origin : origin + horizon]

        forecaster = FourierLagForecaster(period=period).fit(train)
        preds = forecaster.predict(horizon)
        naive = np.resize(train[-period:], horizon)

        model_errs.extend((test - preds).tolist())
        naive_errs.extend((test - naive).tolist())
        abs_pct_errs.extend((np.abs(test - preds) / np.maximum(np.abs(test), 1e-6)).tolist())

    model_rmse = float(np.sqrt(np.mean(np.square(model_errs))))
    naive_rmse = float(np.sqrt(np.mean(np.square(naive_errs))))
    model_mae = float(np.mean(np.abs(model_errs)))
    naive_mae = float(np.mean(np.abs(naive_errs)))
    mase = model_mae / max(naive_mae, 1e-9)
    mape = float(np.mean(abs_pct_errs))

    return {
        "folds": folds,
        "horizon": horizon,
        "model_rmse": round(model_rmse, 4),
        "seasonal_naive_rmse": round(naive_rmse, 4),
        "model_mae": round(model_mae, 4),
        "mase": round(mase, 4),
        "mape": round(mape, 4),
        "rmse_improvement_vs_naive": round((naive_rmse - model_rmse) / max(naive_rmse, 1e-9), 4),
    }
