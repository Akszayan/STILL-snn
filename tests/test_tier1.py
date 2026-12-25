"""Unit tests for Tier-1 baselines (MLP, TCN, DER++, A-GEM) and rliable statistics."""

from __future__ import annotations

import numpy as np
import torch

from still_ml.ann.baselines import (
    ByteTrackedLogitReplayBuffer,
    MLPRiskPredictor,
    OnlineANNCLAgent,
    TCNRiskPredictor,
    evaluate_stream_ann,
)
from still_ml.common.stats_rliable import (
    holm_bonferroni,
    interquartile_mean,
    performance_profile,
    stratified_bootstrap_ci,
)


def test_mlp_and_tcn_param_parity_and_streaming():
    mlp = MLPRiskPredictor(76, 160, 108, 36)
    assert mlp.count_params() == 33_632  # Exact match to STILL SNN!
    tcn = TCNRiskPredictor(76, 64, 3, 5, 36)
    assert 25_000 <= tcn.count_params() <= 38_000

    x = np.random.default_rng(0).normal(0, 0.5, size=(40, 76)).astype(np.float32)
    y = (x[:, :36] > 0.3).astype(np.float32)
    for m in (mlp, tcn):
        yt, yp = evaluate_stream_ann(m, x, y, ep_starts=np.array([0, 20]))
        assert yt.shape == yp.shape == (40, 36)
        assert np.isfinite(yp).all()


def test_logit_replay_buffer_respects_bytes():
    buf = ByteTrackedLogitReplayBuffer(max_bytes=8192, x_dim=76, y_dim=36, seed=0)
    assert buf.bytes_per_entry == (76 + 72) * 4 + 12  # 604 B
    assert buf.allocated_bytes <= 8192
    for i in range(50):
        buf.add(np.full(76, i), np.zeros(36), np.ones(36) * 0.1, step=i)
    assert buf.total_bytes <= 8192
    bx, by, bz = buf.sample(4)
    assert bx.shape == (4, 76) and by.shape == (4, 36) and bz.shape == (4, 36)


def test_derpp_and_agem_online_updates_and_projection():
    rng = np.random.default_rng(5)
    for mode in ("derpp", "agem"):
        m = MLPRiskPredictor(76, 160, 108, 36)
        a = OnlineANNCLAgent(m, mode=mode, replay_max_bytes=65536, seed=0)
        for _ in range(15):
            x = rng.normal(0, 0.5, size=(76,)).astype(np.float32)
            y = (rng.random(36) < 0.2).astype(np.float32)
            loss = a.adapt_step(x, y)
            assert np.isfinite(loss)
        assert a.total_memory_bytes()["total_bytes"] <= m.param_bytes() + 65536

    # Check A-GEM projection eliminates negative inner product
    m = MLPRiskPredictor(76, 160, 108, 36)
    a = OnlineANNCLAgent(m, mode="agem", replay_max_bytes=65536, seed=0)
    g_ref = torch.tensor([1.0, 0.0, 0.0])
    g_bad = torch.tensor([-2.0, 1.0, 0.0])
    g_fix = a._project_agem(g_bad, g_ref)
    assert torch.dot(g_fix, g_ref).item() >= -1e-6


def test_rliable_stats_and_holm():
    vals = [0.1, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.99]
    iqm = interquartile_mean(vals)
    assert abs(iqm - 0.85) < 1e-6

    pt, lo, hi = stratified_bootstrap_ci({"A": [0.80, 0.82, 0.84, 0.86], "B": [0.88, 0.90, 0.92, 0.94]}, n_boot=1000, seed=0)
    assert lo <= pt <= hi

    adj = holm_bonferroni({"p1": 0.001, "p2": 0.02, "p3": 0.04})
    assert abs(adj["p1"] - 0.003) < 1e-9
    assert abs(adj["p2"] - 0.04) < 1e-9
    assert abs(adj["p3"] - 0.04) < 1e-9

    prof = performance_profile([0.5, 0.7, 0.9], np.array([0.4, 0.6, 0.8, 1.0]), higher_is_better=True)
    assert np.allclose(prof, [1.0, 2/3, 1/3, 0.0])
