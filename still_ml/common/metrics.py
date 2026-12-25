"""Prediction calibration and continual-learning metrics (AA, AF, BWT, FWT)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Standard binned ECE in [0, 1]."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if yt.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp < hi if i < n_bins - 1 else yp <= hi)
        if np.any(mask):
            ece += (mask.sum() / yt.size) * abs(yt[mask].mean() - yp[mask].mean())
    return float(ece)


def compute_prediction_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute AUROC, AUPRC, Brier score, and ECE on flattened risk predictions."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    brier = float(np.mean((yp - yt) ** 2))
    ece = expected_calibration_error(yt, yp)
    # Guard degenerate single-class splits cleanly
    if len(np.unique(yt)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(yt, yp))
        auprc = float(average_precision_score(yt, yp))
    return {"auroc": auroc, "auprc": auprc, "brier": brier, "ece": ece}


def compute_cl_metrics(matrix: np.ndarray, random_baseline: np.ndarray | None = None) -> dict[str, float]:
    """Compute standard CL metrics from K x K score matrix a[k, j] (higher is better).

    Rows k = after learning stage k (0..K-1), cols j = evaluated on task j (0..K-1).
    Definitions match Lopez-Paz & Ranzato / Chaudhry et al. / NeuroBench conventions:
      AA  = (1/K) * sum_{j=0}^{K-1} a[K-1, j]
      AF  = (1/(K-1)) * sum_{j=0}^{K-2} (max_{l in [j..K-2]} a[l, j] - a[K-1, j])
      BWT = (1/(K-1)) * sum_{j=0}^{K-2} (a[K-1, j] - a[j, j])
      FWT = (1/(K-1)) * sum_{j=1}^{K-1} (a[j-1, j] - b[j])  (if random_baseline b given)
    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected square K x K matrix, got shape {a.shape}")
    k = a.shape[0]
    aa = float(np.mean(a[k - 1, :]))
    if k < 2:
        return {"aa": aa, "af": 0.0, "bwt": 0.0, "fwt": float("nan")}
    af = float(np.mean([np.max(a[j : k - 1, j]) - a[k - 1, j] for j in range(k - 1)]))
    bwt = float(np.mean([a[k - 1, j] - a[j, j] for j in range(k - 1)]))
    fwt = float("nan")
    if random_baseline is not None:
        b = np.asarray(random_baseline, dtype=np.float64)
        fwt = float(np.mean([a[j - 1, j] - b[j] for j in range(1, k)]))
    return {"aa": aa, "af": af, "bwt": bwt, "fwt": fwt}
