"""rliable-style robust statistics for continual-learning & robotics benchmarks.

Implements:
  - Interquartile Mean (IQM) — Agarwal et al., NeurIPS 2021 ("Statistical Precipice")
  - Stratified bootstrap 95% confidence intervals across curricula/tasks
  - Holm-Bonferroni step-down multiple-testing correction
  - Empirical performance profiles P(metric >= tau) / P(metric <= tau)
"""

from __future__ import annotations

import numpy as np


def interquartile_mean(values: np.ndarray | list[float]) -> float:
    """Mean of the middle 50% of values (robust to outlier seeds/tasks)."""
    a = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    n = a.size
    if n == 0:
        return float("nan")
    if n < 4:
        return float(a.mean())
    q = max(1, int(round(0.25 * n)))
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    if hi <= lo:
        return float(a.mean())
    return float(a[lo:hi].mean())


def stratified_bootstrap_ci(
    strata: dict[str, list[float]],
    stat_fn=interquartile_mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point_est, ci_low, ci_high) resampling strictly within each task/curriculum stratum."""
    keys = sorted(strata.keys())
    arrays = [np.asarray(strata[k], dtype=np.float64) for k in keys]
    point = float(stat_fn(np.concatenate(arrays)))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        resampled = [arr[rng.integers(0, arr.size, size=arr.size)] for arr in arrays]
        boots[b] = stat_fn(np.concatenate(resampled))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi


def cluster_bootstrap_ci(
    by_seed: np.ndarray | list[list[float]],
    stat_fn=interquartile_mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point_est, ci_low, ci_high) resampling independent seed clusters.

    by_seed has shape [n_seeds, n_curricula]; each bootstrap draw samples n_seeds
    seed rows with replacement, preserving all curricula within each seed cluster.
    """
    mat = np.asarray(by_seed, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_seeds = mat.shape[0]
    point = float(stat_fn(mat.reshape(-1)))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        boots[b] = stat_fn(mat[idx].reshape(-1))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error correction to a dict of p-values."""
    items = sorted(p_values.items(), key=lambda kv: (1.0 if np.isnan(kv[1]) else kv[1]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        if np.isnan(p):
            adj[k] = float("nan")
            continue
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def performance_profile(values: np.ndarray | list[float], thresholds: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    """Empirical fraction of runs meeting or beating each threshold tau."""
    a = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    t = np.asarray(thresholds, dtype=np.float64).reshape(1, -1)
    if higher_is_better:
        return (a >= t).mean(axis=0)
    return (a <= t).mean(axis=0)
