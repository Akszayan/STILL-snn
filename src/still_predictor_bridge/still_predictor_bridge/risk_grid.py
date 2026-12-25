"""Pure-Python converter: (H x S) predicted risk probs -> ego OccupancyGrid + SpeedLimit."""

from __future__ import annotations

import math
import numpy as np


def risk_probs_to_grid(
    risk_probs: np.ndarray,
    num_sectors: int = 12,
    num_horizons: int = 3,
    grid_size_m: float = 4.0,
    resolution: float = 0.10,
    max_cost: int = 65,
    prob_floor: float = 0.25,
    horizon_radii_m: tuple[tuple[float, float], ...] = ((0.30, 0.85), (0.85, 1.40), (1.40, 2.00)),
) -> np.ndarray:
    """Map predicted [H, S] risk probabilities in [0, 1] onto an ego-centric 2D grid.

    Returns int8 array of shape (cells, cells) with soft advisory costs [0, max_cost]
    (never lethal 100, and ignoring low background probabilities below prob_floor so
    Nav2 MPPI remains decisive while steering around elevated predicted risk).
    """
    probs = np.clip(np.asarray(risk_probs, dtype=np.float32).reshape(num_horizons, num_sectors), 0.0, 1.0)
    # Deadzone suppresses low baseline noise; rescale [prob_floor, 1.0] -> [0, 1]
    probs = np.clip((probs - prob_floor) / max(1.0 - prob_floor, 1e-6), 0.0, 1.0)
    cells = int(round(grid_size_m / resolution))
    half = grid_size_m / 2.0

    # Pixel centers in base_footprint frame (x forward, y left)
    coords = (np.arange(cells, dtype=np.float32) + 0.5) * resolution - half
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy)
    ang = np.arctan2(yy, xx)  # [-pi, pi]
    # Shift to [0, 2pi) and map to angular sector index
    sector_idx = np.floor(((ang + math.pi) / (2.0 * math.pi)) * num_sectors).astype(np.int32)
    sector_idx = np.clip(sector_idx, 0, num_sectors - 1)

    # Time-weighted collapse across horizons (nearer horizon weighted slightly higher)
    horizon_weights = np.array([1.0, 0.75, 0.55][:num_horizons], dtype=np.float32)
    cost = np.zeros((cells, cells), dtype=np.float32)
    for hi in range(num_horizons):
        r_lo, r_hi = horizon_radii_m[hi]
        mask = (rr >= r_lo) & (rr < r_hi)
        if np.any(mask):
            val = probs[hi, sector_idx[mask]] * horizon_weights[hi] * float(max_cost)
            cost[mask] = np.maximum(cost[mask], val)

    return np.clip(np.round(cost), 0, max_cost).astype(np.int8)


def compute_speed_limit_pct(
    risk_probs: np.ndarray,
    num_sectors: int = 12,
    num_horizons: int = 3,
    min_pct: float = 55.0,
    risk_threshold: float = 0.60,
) -> float:
    """Compute a gentle percentage speed limit [min_pct, 100.0] from forward near-term risk."""
    probs = np.clip(np.asarray(risk_probs, dtype=np.float32).reshape(num_horizons, num_sectors), 0.0, 1.0)
    # Center sectors correspond to forward direction (around angle 0 -> middle bins)
    mid = num_sectors // 2
    fwd_bins = [(mid - 1) % num_sectors, mid % num_sectors, (mid + 1) % num_sectors]
    near_fwd = float(probs[0, fwd_bins].max())
    if near_fwd <= risk_threshold:
        return 100.0
    frac = (near_fwd - risk_threshold) / max(1.0 - risk_threshold, 1e-6)
    return float(max(min_pct, 100.0 - frac * (100.0 - min_pct)))
