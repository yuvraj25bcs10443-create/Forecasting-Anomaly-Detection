"""Reproducible benchmark for rolling-origin forecasting and anomaly detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from .anomaly import detect_ewma_mad_anomalies, detect_hybrid_anomalies
from .forecaster import FourierLagForecaster, rolling_origin_backtest


def generate_synthetic_telemetry(n_points: int = 480, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create hourly demand/telemetry series with trend, 24h seasonality, AR(1) noise, and spikes."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_points, dtype=float)
    seasonal = 12.0 * np.sin(2.0 * np.pi * t / 24.0) + 4.5 * np.cos(4.0 * np.pi * t / 24.0)
    trend = 50.0 + 0.04 * t
    noise = np.zeros(n_points, dtype=float)
    for i in range(1, n_points):
        noise[i] = 0.55 * noise[i - 1] + rng.normal(0.0, 1.3)
    clean = trend + seasonal + noise

    # Inject 10 labeled point & burst anomalies in the final 160-step monitoring window
    labels = np.zeros(n_points, dtype=int)
    anomaly_series = clean.copy()
    spike_indices = [335, 352, 378, 395, 412, 413, 438, 455, 468, 474]
    for idx in spike_indices:
        sign = 1.0 if idx % 2 == 0 else -1.0
        anomaly_series[idx] += sign * rng.uniform(14.0, 20.0)
        labels[idx] = 1
    return clean, anomaly_series, labels


def run_benchmark() -> dict[str, Any]:
    clean_series, anom_series, labels = generate_synthetic_telemetry()

    backtest = rolling_origin_backtest(clean_series, initial_train=240, horizon=24, step=24, period=24)

    # Fit forecaster on first 320 clean points, compute 1-step residuals on monitoring window [320:]
    train_end = 320
    forecaster = FourierLagForecaster(period=24).fit(clean_series[:train_end])
    preds = []
    history = list(clean_series[:train_end])
    for t in range(train_end, len(anom_series)):
        x_step = forecaster._row_features(t, np.asarray(history[-forecaster._max_lag :], dtype=float)).reshape(1, -1)
        y_hat = float(forecaster.model.predict(x_step)[0])
        preds.append(y_hat)
        # Feed median-clamped observation back so spikes don't corrupt autoregressive buffer
        history.append(y_hat if abs(anom_series[t] - y_hat) > 8.0 else float(anom_series[t]))

    mon_y = anom_series[train_end:]
    mon_labels = labels[train_end:]
    residuals = mon_y - np.asarray(preds)

    mad_only, _ = detect_ewma_mad_anomalies(residuals, z_thresh=3.5)
    hybrid = detect_hybrid_anomalies(residuals, mon_y, contamination=0.06, z_thresh=3.5)

    return {
        "series_length": len(clean_series),
        "rolling_origin_backtest": backtest,
        "monitoring_window_points": len(mon_y),
        "injected_anomalies": int(np.sum(mon_labels)),
        "mad_only_f1": round(float(f1_score(mon_labels, mad_only)), 4),
        "hybrid_precision": round(float(precision_score(mon_labels, hybrid["combined_flags"])), 4),
        "hybrid_recall": round(float(recall_score(mon_labels, hybrid["combined_flags"])), 4),
        "hybrid_f1": round(float(f1_score(mon_labels, hybrid["combined_flags"])), 4),
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    out_path = Path(__file__).resolve().parents[2] / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
