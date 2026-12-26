"""Publication-audit unit tests: exact persistent-memory accounting (incl. Adam m+v) & SGD parity."""

from __future__ import annotations

import numpy as np

from still_ml.ann.baselines import MLPRiskPredictor, OnlineANNCLAgent, TCNRiskPredictor
from still_ml.ann.gru import GRURiskPredictor, OnlineGRUAgent
from still_ml.snn.still_v2 import STILLv2OnlineAgent, STILLv2SpikingPredictor


def test_adam_vs_sgd_optimizer_memory_accounting() -> None:
    mlp = MLPRiskPredictor(76, 160, 108, 36)
    ag_adam = OnlineANNCLAgent(mlp, mode="online_replay", replay_max_bytes=0, optimizer_name="adam")
    mb_a = ag_adam.total_memory_bytes(include_optimizer=True)
    assert mb_a["weights_bytes"] == 33632 * 4
    assert mb_a["optimizer_bytes"] == 2 * 33632 * 4
    assert mb_a["replay_bytes"] == 0
    assert mb_a["total_persistent_bytes"] == mb_a["weights_bytes"] + mb_a["optimizer_bytes"]
    assert mb_a["total_bytes"] == mb_a["total_persistent_bytes"]

    # Backwards-compatible default omits optimizer bytes unless requested
    assert ag_adam.total_memory_bytes()["total_bytes"] == mb_a["weights_bytes"]

    ag_sgd = OnlineANNCLAgent(mlp, mode="online_replay", replay_max_bytes=0, optimizer_name="sgd")
    mb_s = ag_sgd.total_memory_bytes(include_optimizer=True)
    assert mb_s["optimizer_bytes"] == 0
    assert mb_s["total_persistent_bytes"] == mb_s["weights_bytes"]

    # Zero-replay step works cleanly without buffer
    x = np.zeros(76, dtype=np.float32)
    y = np.zeros(36, dtype=np.float32)
    assert np.isfinite(ag_adam.adapt_step(x, y))
    assert np.isfinite(ag_sgd.adapt_step(x, y))


def test_gru_and_tcn_and_still_memory_parity() -> None:
    gru = GRURiskPredictor(76, 64, 64, 36)
    ag_g = OnlineGRUAgent(gru, mode="online_ft")
    mb_g = ag_g.total_memory_bytes(include_optimizer=True)
    assert mb_g["optimizer_bytes"] == 2 * gru.param_bytes()
    assert mb_g["total_persistent_bytes"] > 380_000

    tcn = TCNRiskPredictor(76, 64, 3, 5, 36)
    ag_t = OnlineANNCLAgent(tcn, mode="online_replay", replay_max_bytes=0, optimizer_name="adam")
    assert ag_t.total_memory_bytes(include_optimizer=True)["optimizer_bytes"] == 2 * tcn.param_bytes()

    snn = STILLv2SpikingPredictor(76, 160, 108, 36, timesteps=4, encoding="direct")
    ag_s = STILLv2OnlineAgent(snn, mode="still_v2_full", replay_max_bytes=0)
    mb_s = ag_s.total_memory_bytes()
    # Exact OTTT trace (1,376 B) + RMS (1,216 B) + metaplasticity (1,216 B) + AGMP gate (32 B) = 3,840 B
    assert mb_s["trace_bytes"] == 1376
    assert mb_s["metadata_bytes"] == 3840
    assert mb_s["total_bytes"] == 141876
    # STILL 0B persistent RAM is >2.7x smaller than Adam GRU/MLP 0B persistent RAM
    assert mb_s["total_bytes"] < 0.40 * mb_g["total_persistent_bytes"]
