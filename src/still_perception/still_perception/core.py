"""Pure-NumPy feature extraction & delayed self-supervised outcome labeling.

Strictly ego-observable (zero simulator oracle poses, zero task IDs).
Shared identically between Branch A (STILL SNN) and Branch B (GRU ANN).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    num_lidar_sectors: int = 36
    num_output_sectors: int = 12
    lidar_min_range: float = 0.16
    lidar_max_range: float = 8.0
    max_linear_vel: float = 0.70
    max_angular_vel: float = 2.80
    include_delta_lidar: bool = True
    horizons_sec: tuple[float, ...] = (0.5, 1.0, 2.0)
    sample_rate_hz: float = 10.0
    near_miss_clearance_m: float = 0.42

    @property
    def feature_dim(self) -> int:
        base = self.num_lidar_sectors * (2 if self.include_delta_lidar else 1)
        return base + 4  # v, w, sin(goal_angle), cos(goal_angle)

    @property
    def target_dim(self) -> int:
        return self.num_output_sectors * len(self.horizons_sec)

    @property
    def horizon_steps(self) -> tuple[int, ...]:
        return tuple(max(1, int(round(h * self.sample_rate_hz))) for h in self.horizons_sec)


def sector_min_ranges(
    ranges: np.ndarray,
    num_sectors: int,
    r_min: float,
    r_max: float,
    noise_stddev: float = 0.0,
    sector_dropout_prob: float = 0.0,
    max_dropout_width: int = 0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pool raw 360-deg LaserScan ranges into angular min-range sectors [r_min, r_max]."""
    arr = np.asarray(ranges, dtype=np.float32).copy()
    arr = np.where(np.isfinite(arr), arr, r_max)
    arr = np.clip(arr, r_min, r_max)

    if noise_stddev > 0.0 and rng is not None:
        arr = np.clip(arr + rng.normal(0.0, noise_stddev, size=arr.shape).astype(np.float32), r_min, r_max)

    # Split evenly across angular sectors (min range = closest obstacle in sector)
    chunks = np.array_split(arr, num_sectors)
    pooled = np.array([float(c.min()) for c in chunks], dtype=np.float32)

    if sector_dropout_prob > 0.0 and max_dropout_width > 0 and rng is not None:
        if rng.random() < sector_dropout_prob:
            width = int(rng.integers(1, max_dropout_width + 1))
            start = int(rng.integers(0, num_sectors))
            for k in range(width):
                pooled[(start + k) % num_sectors] = r_max

    return pooled


def extract_features(
    sector_ranges: np.ndarray,
    prev_proximity: np.ndarray | None,
    lin_vel: float,
    ang_vel: float,
    goal_bearing_rad: float,
    cfg: FeatureConfig = FeatureConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized shared feature vector x_t and current proximity p_t.

    Proximity p_t = 1 - clip((r - r_min) / (r_max - r_min), 0, 1) so close
    obstacles yield values near 1.0 (ideal for both GRU and spike encoding).
    """
    span = max(cfg.lidar_max_range - cfg.lidar_min_range, 1e-6)
    proximity = 1.0 - np.clip((sector_ranges - cfg.lidar_min_range) / span, 0.0, 1.0)
    proximity = proximity.astype(np.float32)

    parts = [proximity]
    if cfg.include_delta_lidar:
        if prev_proximity is None:
            delta = np.zeros_like(proximity)
        else:
            delta = np.clip(proximity - prev_proximity, -1.0, 1.0).astype(np.float32)
        parts.append(delta)

    v_norm = float(np.clip(lin_vel / max(cfg.max_linear_vel, 1e-6), -1.0, 1.0))
    w_norm = float(np.clip(ang_vel / max(cfg.max_angular_vel, 1e-6), -1.0, 1.0))
    parts.append(np.array([v_norm, w_norm, math.sin(goal_bearing_rad), math.cos(goal_bearing_rad)], dtype=np.float32))

    x_t = np.concatenate(parts, axis=0).astype(np.float32)
    return x_t, proximity


class DelayedOutcomeBuffer:
    """Self-supervised ring buffer that emits risk labels ONLY after max_horizon steps.

    Given a past sample (t, x_t) and subsequent ego-observable sector clearances
    plus contact flags over [t+1 .. t+h], computes binary risk y[h, s] = 1 if
    minimum clearance in sector s dropped below cfg.near_miss_clearance_m OR a
    physical bumper contact occurred anywhere within horizon h.

    Guarantees ZERO future-information leakage and ZERO task-ID metadata.
    """

    def __init__(self, cfg: FeatureConfig = FeatureConfig()) -> None:
        self.cfg = cfg
        self.h_steps = cfg.horizon_steps
        self.max_h = max(self.h_steps)
        # Stores tuples: (step_idx, x_t, out_sector_min_ranges, contact_flag)
        self._buf: deque[tuple[int, np.ndarray, np.ndarray, bool]] = deque()
        self._step = 0

    def push(
        self,
        x_t: np.ndarray,
        raw_sector_ranges: np.ndarray,
        contact: bool = False,
    ) -> tuple[int, np.ndarray, np.ndarray] | None:
        """Push current observation; return (labeled_step_idx, x_past, y_past) if ready."""
        out_ranges = self._downsample_min(raw_sector_ranges, self.cfg.num_output_sectors)
        self._buf.append((self._step, x_t.astype(np.float32).copy(), out_ranges, bool(contact)))
        self._step += 1

        if len(self._buf) <= self.max_h:
            return None

        past_step, x_past, _, _ = self._buf.popleft()
        # Buffer now starts at past_step + 1 and has length >= max_h
        y = np.zeros((len(self.h_steps), self.cfg.num_output_sectors), dtype=np.float32)
        for hi, h in enumerate(self.h_steps):
            any_contact = False
            min_r = np.full(self.cfg.num_output_sectors, np.inf, dtype=np.float32)
            for k in range(h):
                _, _, future_r, future_c = self._buf[k]
                min_r = np.minimum(min_r, future_r)
                if future_c:
                    any_contact = True
            risk = (min_r <= self.cfg.near_miss_clearance_m).astype(np.float32)
            if any_contact:
                # Bumper contact elevates risk on the closest sector(s) to guarantee positive signal
                closest = int(np.argmin(min_r))
                risk[closest] = 1.0
            y[hi] = risk

        return past_step, x_past, y.reshape(-1)

    @staticmethod
    def _downsample_min(arr: np.ndarray, out_bins: int) -> np.ndarray:
        chunks = np.array_split(np.asarray(arr, dtype=np.float32), out_bins)
        return np.array([float(c.min()) for c in chunks], dtype=np.float32)

    def reset(self) -> None:
        self._buf.clear()
