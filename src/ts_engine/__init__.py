"""Time-series forecasting, rolling-origin backtesting, and anomaly detection."""

from .anomaly import detect_ewma_mad_anomalies, detect_hybrid_anomalies
from .forecaster import FourierLagForecaster, rolling_origin_backtest

__all__ = [
    "FourierLagForecaster",
    "detect_ewma_mad_anomalies",
    "detect_hybrid_anomalies",
    "rolling_origin_backtest",
]
