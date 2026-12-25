"""Shared continual-learning primitives, metrics, and modeled energy accounting."""

from still_ml.common.energy import (
    HOROWITZ_45NM_PJ,
    EnergyBreakdown,
    break_even_sparsity,
    model_layer_energy,
)
from still_ml.common.metrics import (
    compute_cl_metrics,
    compute_prediction_metrics,
    expected_calibration_error,
)
from still_ml.common.novelty import DualTimescaleNoveltyGate
from still_ml.common.replay import ByteTrackedReplayBuffer

__all__ = [
    "ByteTrackedReplayBuffer",
    "DualTimescaleNoveltyGate",
    "EnergyBreakdown",
    "HOROWITZ_45NM_PJ",
    "break_even_sparsity",
    "compute_cl_metrics",
    "compute_prediction_metrics",
    "expected_calibration_error",
    "model_layer_energy",
]
