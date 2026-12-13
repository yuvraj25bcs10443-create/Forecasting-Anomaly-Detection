"""Residual EWMA + robust MAD z-score + IsolationForest anomaly detection."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def detect_ewma_mad_anomalies(
    residuals: np.ndarray,
    alpha: float = 0.25,
    z_thresh: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Flag anomalies using robust Median Absolute Deviation (MAD) over EWMA-smoothed residuals."""
    r = np.asarray(residuals, dtype=float)
    ewma = np.empty_like(r)
    ewma[0] = r[0]
    for i in range(1, len(r)):
        ewma[i] = alpha * r[i] + (1.0 - alpha) * ewma[i - 1]

    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    robust_scale = max(1.4826 * mad, 1e-6)
    z_scores = np.abs(r - med) / robust_scale
    flags = (z_scores > z_thresh).astype(int)
    return flags, z_scores


def detect_hybrid_anomalies(
    residuals: np.ndarray,
    series: np.ndarray,
    contamination: float = 0.03,
    z_thresh: float = 3.5,
) -> dict[str, object]:
    """Combine robust MAD residual thresholding with multivariate IsolationForest."""
    mad_flags, z_scores = detect_ewma_mad_anomalies(residuals, z_thresh=z_thresh)
    diff1 = np.diff(series, prepend=series[0])
    feats = np.column_stack([residuals, diff1, z_scores])

    iso = IsolationForest(contamination=contamination, random_state=42)
    iso_flags = (iso.fit_predict(feats) == -1).astype(int)

    combined = ((mad_flags == 1) | (iso_flags == 1)).astype(int)
    return {
        "mad_flags": mad_flags,
        "iso_flags": iso_flags,
        "combined_flags": combined,
        "z_scores": z_scores,
    }
