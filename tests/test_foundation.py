"""Unit tests verifying STILL foundation correctness and fairness invariants."""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "still_perception"))
sys.path.insert(0, str(REPO / "src" / "still_predictor_bridge"))
sys.path.insert(0, str(REPO / "src" / "still_sim"))

from still_ml.common import (
    ByteTrackedReplayBuffer,
    DualTimescaleNoveltyGate,
    HOROWITZ_45NM_PJ,
    break_even_sparsity,
    compute_cl_metrics,
    compute_prediction_metrics,
    model_layer_energy,
)
from still_perception.core import DelayedOutcomeBuffer, FeatureConfig, extract_features, sector_min_ranges
from still_predictor_bridge.risk_grid import compute_speed_limit_pct, risk_probs_to_grid
from still_sim.obstacle_controller import evaluate_obstacle_xy


def test_feature_dim_and_delayed_label_no_leak():
    cfg = FeatureConfig()
    assert cfg.feature_dim == 76
    assert cfg.target_dim == 36
    assert cfg.horizon_steps == (5, 10, 20)

    buf = DelayedOutcomeBuffer(cfg)
    rng = np.random.default_rng(0)
    prev = None
    ready_steps = []

    for t in range(25):
        raw = np.full(720, 3.0, dtype=np.float32)
        if t == 12:
            raw[0:30] = 0.25  # near-miss event at t=12 in sector 0
        sec = sector_min_ranges(raw, cfg.num_lidar_sectors, cfg.lidar_min_range, cfg.lidar_max_range, rng=rng)
        x_t, prev = extract_features(sec, prev, 0.3, 0.0, 0.1, cfg)
        assert x_t.shape == (76,)
        res = buf.push(x_t, sec, contact=(t == 12))
        if t < 20:
            assert res is None, f"Label leaked early at step {t}"
        else:
            step_idx, x_past, y_past = res
            assert step_idx == t - 20
            assert x_past.shape == (76,)
            assert y_past.shape == (36,)
            y_grid = y_past.reshape(3, 12)
            # For past_step=2, t=12 is 10 steps ahead -> horizon 1.0s (idx 1) and 2.0s (idx 2) see it, 0.5s (idx 0) does NOT!
            if step_idx == 2:
                assert y_grid[0, 0] == 0.0
                assert y_grid[1, 0] == 1.0
                assert y_grid[2, 0] == 1.0
            ready_steps.append(step_idx)
    assert ready_steps == [0, 1, 2, 3, 4]


def test_byte_tracked_replay_respects_ceiling():
    max_bytes = 4096
    buf = ByteTrackedReplayBuffer(max_bytes=max_bytes, x_dim=76, y_dim=36, seed=42)
    assert buf.allocated_bytes <= max_bytes
    for i in range(200):
        buf.add(np.full(76, float(i)), np.zeros(36), step=i)
    assert buf.total_bytes <= max_bytes
    assert len(buf) == buf.capacity
    xs, ys = buf.sample(8)
    assert xs.shape == (8, 76) and ys.shape == (8, 36)


def test_novelty_gate_noise_vs_shift():
    gate = DualTimescaleNoveltyGate(alpha_fast=0.2, alpha_slow=0.02, z_threshold=2.0, warmup_steps=30)
    rng = np.random.default_rng(7)
    # Stationary noisy stream -> gain should stay low after warmup
    gains_noise = [gate.update(0.3 + rng.normal(0.0, 0.08))[0] for _ in range(150)]
    assert np.mean(gains_noise[-50:]) < 0.35

    # Abrupt domain shift -> gain should jump sharply
    gains_shift = [gate.update(1.2 + rng.normal(0.0, 0.05))[0] for _ in range(15)]
    assert max(gains_shift) > 0.75


def test_cl_and_prediction_metrics():
    a = np.array([
        [0.90, 0.40, 0.35],
        [0.80, 0.88, 0.45],
        [0.75, 0.82, 0.91],
    ])
    m = compute_cl_metrics(a, random_baseline=[0.5, 0.5, 0.5])
    assert np.isclose(m["aa"], (0.75 + 0.82 + 0.91) / 3.0)
    assert np.isclose(m["bwt"], ((0.75 - 0.90) + (0.82 - 0.88)) / 2.0)
    assert np.isclose(m["af"], ((0.90 - 0.75) + (0.88 - 0.82)) / 2.0)
    assert np.isclose(m["fwt"], ((0.40 - 0.50) + (0.45 - 0.50)) / 2.0)

    yt = np.array([0, 0, 1, 1])
    yp = np.array([0.1, 0.2, 0.8, 0.9])
    pm = compute_prediction_metrics(yt, yp)
    assert pm["auroc"] == 1.0 and pm["auprc"] == 1.0 and pm["brier"] < 0.05


def test_horowitz_energy_matches_reference():
    assert pytest.approx(break_even_sparsity(0.23, 0.10, 10), abs=1e-4) == 0.77
    assert pytest.approx(break_even_sparsity(0.23, 0.10, 25), abs=1e-4) == 0.908
    assert pytest.approx(break_even_sparsity(0.23, 0.03, 10), abs=1e-3) == 0.2333

    int8_1mb = model_layer_energy(
        "INT8 ANN 1MB SRAM", 100_000, 1, 100_000, HOROWITZ_45NM_PJ["int8_mac"],
        12_500, HOROWITZ_45NM_PJ["sram_1mb_64b"], inference_window_ms=1.0, sram_mb_active=0.1,
    )
    assert pytest.approx(int8_1mb.dynamic_total_uj, abs=1e-3) == 1.273
    assert pytest.approx(int8_1mb.leakage_uj, abs=1e-3) == 10.0

    snn_dist = model_layer_energy(
        "SNN T=10 92.9% sparse 32kB SRAM", 100_000, 1, 71_000, HOROWITZ_45NM_PJ["int32_add"],
        8_875, HOROWITZ_45NM_PJ["sram_32kb_64b"], inference_window_ms=1.0, sram_mb_active=0.1,
    )
    assert pytest.approx(snn_dist.dynamic_total_uj, abs=1e-3) == 0.185


def test_risk_grid_never_lethal_and_speed_limit_bounds():
    probs = np.ones((3, 12), dtype=np.float32)
    grid = risk_probs_to_grid(probs, max_cost=95)
    assert grid.dtype == np.int8
    assert grid.max() <= 95 and grid.min() >= 0
    assert compute_speed_limit_pct(probs) == pytest.approx(55.0)
    assert compute_speed_limit_pct(np.zeros((3, 12))) == pytest.approx(100.0)


def test_obstacle_controller_determinism():
    obs = {"name": "m1", "speed": 0.5, "pattern": "ping_pong", "waypoints": [[-2.0, 0.0], [2.0, 0.0]]}
    assert evaluate_obstacle_xy(obs, 0.0) == pytest.approx((-2.0, 0.0))
    assert evaluate_obstacle_xy(obs, 4.0) == pytest.approx((0.0, 0.0))
    assert evaluate_obstacle_xy(obs, 8.0) == pytest.approx((2.0, 0.0))
    assert evaluate_obstacle_xy(obs, 16.0) == pytest.approx((-2.0, 0.0))
