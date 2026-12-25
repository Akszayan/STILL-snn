"""Byte-tracked, task-boundary-free experience replay buffer.

Both Branch A (STILL SNN) and Branch B (GRU ANN) share this exact buffer
implementation and byte ceiling so replay comparisons are strictly fair.
"""

from __future__ import annotations

import numpy as np


class ByteTrackedReplayBuffer:
    """Reservoir-sampling replay buffer bounded strictly by total bytes.

    Tracks payload bytes (x, y arrays) PLUS per-entry bookkeeping metadata
    (step index int64 + score float32 = 12 bytes/entry).
    """

    METADATA_BYTES_PER_ENTRY = 12  # int64 step + float32 priority/loss

    def __init__(
        self,
        max_bytes: int,
        x_dim: int,
        y_dim: int,
        dtype: np.dtype = np.float32,
        seed: int = 0,
    ) -> None:
        self.max_bytes = int(max_bytes)
        self.x_dim = int(x_dim)
        self.y_dim = int(y_dim)
        self.dtype = np.dtype(dtype)
        self.rng = np.random.default_rng(seed)

        self.bytes_per_entry = (self.x_dim + self.y_dim) * self.dtype.itemsize + self.METADATA_BYTES_PER_ENTRY
        self.capacity = self.max_bytes // self.bytes_per_entry
        if self.capacity <= 0:
            raise ValueError(
                f"max_bytes={self.max_bytes} too small for one entry ({self.bytes_per_entry} bytes)."
            )

        self._x = np.zeros((self.capacity, self.x_dim), dtype=self.dtype)
        self._y = np.zeros((self.capacity, self.y_dim), dtype=self.dtype)
        self._steps = np.zeros(self.capacity, dtype=np.int64)
        self._scores = np.zeros(self.capacity, dtype=np.float32)
        self._size = 0
        self._seen = 0

    def __len__(self) -> int:
        return self._size

    @property
    def total_bytes(self) -> int:
        """Exact memory used by stored entries + metadata (bytes)."""
        return self._size * self.bytes_per_entry

    @property
    def allocated_bytes(self) -> int:
        """Peak backing-array bytes allocated (always <= max_bytes)."""
        return self.capacity * self.bytes_per_entry

    def add(self, x: np.ndarray, y: np.ndarray, step: int = 0, score: float = 0.0) -> bool:
        """Insert (x, y) via Vitter's Algorithm R reservoir sampling (task-boundary-free)."""
        x_arr = np.asarray(x, dtype=self.dtype).reshape(self.x_dim)
        y_arr = np.asarray(y, dtype=self.dtype).reshape(self.y_dim)
        self._seen += 1

        if self._size < self.capacity:
            idx = self._size
            self._size += 1
        else:
            j = int(self.rng.integers(0, self._seen))
            if j >= self.capacity:
                return False
            idx = j

        self._x[idx] = x_arr
        self._y[idx] = y_arr
        self._steps[idx] = int(step)
        self._scores[idx] = float(score)
        return True

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample up to batch_size entries uniformly without replacement (when possible)."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        replace = batch_size > self._size
        idxs = self.rng.choice(self._size, size=batch_size, replace=replace)
        return self._x[idxs].copy(), self._y[idxs].copy()

    def clear(self) -> None:
        self._size = 0
        self._seen = 0
