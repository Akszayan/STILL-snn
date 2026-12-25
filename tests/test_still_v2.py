"""Unit tests verifying STILL v2 architecture, OTTT byte savings, and zero-BPTT online learning."""

from __future__ import annotations

import numpy as np
import torch

from still_ml.snn import (
    STILLOnlineAgent,
    STILLSpikingPredictor,
    STILLv2OnlineAgent,
    STILLv2SpikingPredictor,
    evaluate_stream_snn_v2,
    train_offline_init_snn_v2,
)


def test_still_v2_ottt_slashes_trace_bytes():
    m1 = STILLSpikingPredictor(76, 160, 108, 36, timesteps=8)
    a1 = STILLOnlineAgent(m1, mode="local_replay", replay_max_bytes=100_000, use_homeostasis=False)
    v1_trace_bytes = a1.total_memory_bytes()["metadata_bytes"]

    m2 = STILLv2SpikingPredictor(76, 160, 108, 36, timesteps=4, encoding="direct")
    a2 = STILLv2OnlineAgent(m2, mode="still_v2_full", replay_max_bytes=100_000, feedback_mode="symmetric")
    v2_mem = a2.total_memory_bytes()
    assert v2_mem["trace_bytes"] == (76 + 160 + 108) * 4
    assert v2_mem["trace_bytes"] < v1_trace_bytes * 0.05  # >95% trace memory reduction!
    assert v2_mem["total_bytes"] == (
        v2_mem["weights_bytes"] + v2_mem["state_bytes"] + v2_mem["replay_bytes"] + v2_mem["metadata_bytes"]
    )


def test_still_v2_persistent_state_changes_output_and_resets():
    torch.manual_seed(0)
    m = STILLv2SpikingPredictor(76, 64, 48, 36, timesteps=4, encoding="direct")
    a = STILLv2OnlineAgent(m, mode="frozen")
    x = np.random.default_rng(1).normal(0.0, 0.5, size=(76,)).astype(np.float32)

    p1 = a.predict_step(x)
    p2 = a.predict_step(x)
    # Persistent streaming membrane state carries context across consecutive frames!
    assert not np.allclose(p1, p2)

    a.reset_stream_state()
    p3 = a.predict_step(x)
    assert np.allclose(p1, p3, atol=1e-6)


def test_still_v2_online_all_three_layers_plastic_zero_backprop():
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    m = STILLv2SpikingPredictor(76, 64, 48, 36, timesteps=4, encoding="direct", kwta_frac=0.35)
    w1_0 = m.fc1.weight.data.clone()
    w2_0 = m.fc2.weight.data.clone()
    w3_0 = m.readout.weight.data.clone()

    a = STILLv2OnlineAgent(
        m,
        mode="still_v2_full",
        lr_local=1e-2,
        plastic_fc1=True,
        feedback_mode="erbp",
        use_metaplasticity=True,
        use_astrocyte_gate=True,
        replay_max_bytes=65536,
    )
    for _ in range(25):
        x = rng.normal(0.0, 0.6, size=(76,)).astype(np.float32)
        y = (rng.random(36) < 0.25).astype(np.float32)
        loss = a.adapt_step(x, y)
        assert np.isfinite(loss)
        # Strictly ZERO autograd graph accumulated on online weights
        assert m.fc1.weight.grad is None
        assert m.fc2.weight.grad is None
        assert m.readout.weight.grad is None

    assert not torch.allclose(m.fc1.weight.data, w1_0)
    assert not torch.allclose(m.fc2.weight.data, w2_0)
    assert not torch.allclose(m.readout.weight.data, w3_0)
    assert a.nu_h1.max().item() > 0.0
    assert 0.35 <= a.last_gain <= 1.0


def test_still_v2_offline_tmc_and_streaming_eval():
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 0.5, size=(120, 76)).astype(np.float32)
    y = ((x[:, :36] > 0.4).astype(np.float32))
    m = STILLv2SpikingPredictor(76, 64, 48, 36, timesteps=4, encoding="direct")
    train_offline_init_snn_v2(m, x, y, epochs=4, lr=3e-3, batch_size=32, pos_weight=1.5, device="cpu", seed=0, use_tmc=True)
    yt, yp, ops = evaluate_stream_snn_v2(m, x, y, ep_starts=np.array([0, 60]))
    assert yt.shape == yp.shape == (120, 36)
    assert np.isfinite(yp).all()
    assert 0.0 <= ops["spike_layer_sparsity"] <= 1.0
    # Heterogeneous PLIF betas span multiple timescales
    assert (m.beta1.max() - m.beta1.min()).item() > 0.3
