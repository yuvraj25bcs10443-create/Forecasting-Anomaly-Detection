# Time-Series Forecasting & Anomaly Detection

[![CI](https://github.com/yuvraj25bcs10443-create/Forecasting-Anomaly-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvraj25bcs10443-create/Forecasting-Anomaly-Detection/actions/workflows/ci.yml)

Multi-step autoregressive Fourier + Ridge forecaster with leak-free rolling-origin expanding-window backtesting (`RMSE`, `MAE`, `MASE`, `MAPE`) and residual EWMA + robust MAD + `IsolationForest` anomaly detection.

## Verified Benchmark (`480` Steps, `10` Rolling-Origin Folds, `24`-Step Horizon)
| Metric | Result |
| :--- | :--- |
| Forecast RMSE vs. Seasonal Naive | `1.6396` vs. `2.4294` (**`32.51%` improvement**) |
| `MASE` / `MAPE` | `0.6405` / `1.99%` |
| Hybrid Anomaly Detection (`EWMA + MAD + IsolationForest`) | `0.9524` F1 (`1.0` recall, `0.9091` precision; `1.0` MAD-only F1) |

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m ts_engine.benchmark
```
