# Time-Series Forecasting, Backtesting & Anomaly Detection Engine

Multi-step autoregressive Fourier + Ridge forecaster with leak-free rolling-origin expanding-window backtesting (`RMSE`, `MAE`, `MASE`, `MAPE`) and residual EWMA + robust MAD + `IsolationForest` anomaly detection.

## Quickstart

```bash
pytest -v
PYTHONPATH=src python -m ts_engine.benchmark
```
