"""Tests for rolling-origin forecasting and residual anomaly detection."""

from ts_engine.benchmark import run_benchmark


def test_forecasting_and_anomaly_benchmark():
    metrics = run_benchmark()
    bt = metrics["rolling_origin_backtest"]
    assert bt["folds"] >= 8
    assert bt["mase"] < 0.75
    assert bt["rmse_improvement_vs_naive"] > 0.30
    assert metrics["hybrid_f1"] >= 0.85
