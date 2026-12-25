"""Dual-timescale novelty gate separating domain shifts from stationary sensor noise.

Addresses the Environment C trap: raw prediction error stays elevated under
stationary Gaussian LiDAR noise, which would keep a naive threshold gate
permanently open. Comparing a fast EMA against a slow baseline EMA normalized
by the running std suppresses stationary noise while reacting to abrupt shifts.
"""

from __future__ import annotations

import math


class DualTimescaleNoveltyGate:
    """Task-boundary-free plasticity gain controller outputting g in [g_min, g_max]."""

    def __init__(
        self,
        alpha_fast: float = 0.15,
        alpha_slow: float = 0.01,
        z_threshold: float = 2.0,
        z_scale: float = 1.0,
        g_min: float = 0.05,
        g_max: float = 1.0,
        eps: float = 1e-4,
        warmup_steps: int = 30,
    ) -> None:
        self.alpha_fast = float(alpha_fast)
        self.alpha_slow = float(alpha_slow)
        self.z_threshold = float(z_threshold)
        self.z_scale = float(z_scale)
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.eps = float(eps)
        self.warmup_steps = int(warmup_steps)
        self.reset()

    def reset(self) -> None:
        self._steps = 0
        self._fast = 0.0
        self._slow = 0.0
        self._var = 1e-3

    def update(self, signal: float) -> tuple[float, float]:
        """Update with scalar loss / spike-rate / ISI-CV shift. Returns (gain, z_score)."""
        val = float(signal)
        self._steps += 1
        if self._steps == 1:
            self._fast = val
            self._slow = val
            self._var = max(abs(val) * 0.1, self.eps) ** 2
            return self.g_min, 0.0

        self._fast = (1.0 - self.alpha_fast) * self._fast + self.alpha_fast * val

        # Score against the PRIOR slow baseline so an abrupt shift doesn't inflate
        # its own denominator before triggering plasticity.
        if self._steps >= self.warmup_steps:
            std_prev = max(math.sqrt(self._var), self.eps)
            z = (self._fast - self._slow) / std_prev
            logit = max(-30.0, min(30.0, (z - self.z_threshold) / max(self.z_scale, 1e-6)))
            sig = 1.0 / (1.0 + math.exp(-logit))
            gain = self.g_min + (self.g_max - self.g_min) * sig
        else:
            z = 0.0
            gain = self.g_min

        diff_slow = val - self._slow
        # Robust (Huber-clipped) variance update prevents a single domain shift
        # from instantly blowing up std and masking itself on subsequent steps.
        if self._steps >= self.warmup_steps:
            clip_lim = 3.0 * max(math.sqrt(self._var), self.eps)
            diff_var = max(-clip_lim, min(clip_lim, diff_slow))
        else:
            diff_var = diff_slow
        self._slow = (1.0 - self.alpha_slow) * self._slow + self.alpha_slow * val
        self._var = (1.0 - self.alpha_slow) * self._var + self.alpha_slow * (diff_var ** 2)
        return float(gain), float(z)
