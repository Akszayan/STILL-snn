"""STILL v2 — Literature-backed Spiking Neural Network for Online Continual Learning.

Integrates verified advances from 2022–2026 neuromorphic research:
  1. Direct analog input encoding (DIET-SNN / low-latency SNNs) — eliminates front-end
     spike quantization bottleneck (delta_rate kept selectable for controlled ablation).
  2. Multi-timescale learnable Parametric LIF (PLIF / DH-LIF, Zheng et al. Nat. Comm. 2024):
     per-neuron membrane decay initialized across beta in [0.50, 0.96] for short & long horizons.
  3. Persistent cross-frame streaming membrane state (reset ONLY at episode boundaries,
     matching GRU hidden-state recurrence) with T=4 internal sub-steps (~2x faster than v1 T=8).
  4. Non-spiking leaky membrane-potential readout (V_out) + Temporal Model Calibration
     (TMC, Yan et al. ICML 2025) + scalar temperature calibration for Brier/ECE sharpness.
  5. OTTT neuron-local weighted pre-synaptic traces (Xiao et al., NeurIPS 2022):
     O(N) bytes (~1.4 KiB) instead of v1's dense O(N*M) traces (84.7 KiB — 98.4% reduction!),
     enabling ALL 3 layers (fc1, fc2, readout) to adapt online with ZERO backpropagation.
  6. Per-neuron activity-dependent metaplasticity (TACOS, arXiv:2409.00021; CLP-SNN on
     Loihi 2, Hajizada et al. arXiv:2511.01553) + soft astrocyte gate (AGMP, Dong & He,
     Frontiers Jan 2026) + local per-neuron RMS normalization (Adam-like scale invariance
     in ~1.2 KiB!) + optional soft kWTA lateral inhibition for quasi-orthogonal subnetworks.

Scientific honesty:
  - Offline warm-start: surrogate-gradient BPTT with TMC loss on Stage 0 ONLY.
  - Online continual learning: strictly @torch.no_grad(), ZERO backpropagation.
  - Every single tensor/buffer byte is tracked transparently in total_memory_bytes().
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from still_ml.common.novelty import DualTimescaleNoveltyGate
from still_ml.common.replay import ByteTrackedReplayBuffer
from still_ml.snn.still_snn import _FastSigmoidSpike, encode_spikes


def _inv_sigmoid(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _apply_soft_kwta(u: torch.Tensor, frac: float) -> torch.Tensor:
    """Suppress weak suprathreshold neurons so at most frac*N fire per step (quasi-orthogonal codes)."""
    if frac <= 0.0 or frac >= 1.0:
        return u
    k = max(1, int(round(u.shape[-1] * frac)))
    kth = torch.topk(u, k=k, dim=-1).values[..., -1:]
    # Subtract the k-th threshold gap (only fires top-k neurons that are already >= 0)
    return torch.where(u >= kth, u, u - (kth.clamp_min(0.0) + 1e-3))


class STILLv2SpikingPredictor(nn.Module):
    """Multi-timescale PLIF SNN with persistent streaming state, V_mem readout & optional kWTA."""

    def __init__(
        self,
        input_dim: int = 76,
        h1_dim: int = 160,
        h2_dim: int = 108,
        output_dim: int = 36,
        timesteps: int = 4,
        encoding: str = "direct",
        beta_min: float = 0.50,
        beta_max: float = 0.96,
        threshold_init: float = 1.0,
        kwta_frac: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.h1_dim = int(h1_dim)
        self.h2_dim = int(h2_dim)
        self.output_dim = int(output_dim)
        self.timesteps = int(timesteps)
        self.encoding = encoding
        self.kwta_frac = float(kwta_frac)

        self.fc1 = nn.Linear(input_dim, h1_dim)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.readout = nn.Linear(h2_dim, output_dim)

        # Heterogeneous multi-timescale learnable PLIF decays (DH-LIF / PLIF)
        b1_init = torch.linspace(beta_min, beta_max, h1_dim)
        b2_init = torch.linspace(beta_min, beta_max, h2_dim)
        bout_init = torch.full((output_dim,), 0.65)
        self.logit_beta1 = nn.Parameter(torch.tensor([_inv_sigmoid(v.item()) for v in b1_init]))
        self.logit_beta2 = nn.Parameter(torch.tensor([_inv_sigmoid(v.item()) for v in b2_init]))
        self.logit_beta_out = nn.Parameter(torch.tensor([_inv_sigmoid(v.item()) for v in bout_init]))

        # Calibrated scalar output temperature (4 B)
        self.log_temp = nn.Parameter(torch.zeros(1))

        # Adaptive/homeostatic thresholds (buffers, counted in state_bytes)
        self.register_buffer("thr1", torch.full((h1_dim,), float(threshold_init)))
        self.register_buffer("thr2", torch.full((h2_dim,), float(threshold_init)))

    @property
    def beta1(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_beta1)

    @property
    def beta2(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_beta2)

    @property
    def beta_out(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_beta_out)

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.log_temp).clamp(0.25, 5.0)

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        return_stats: bool = False,
        return_per_step: bool = False,
        return_state: bool = False,
    ):
        """Run T spiking sub-steps on x [B, D] with optional persistent (mem1, mem2, v_out) state."""
        bsz = x.shape[0]
        dev = x.device
        dtype = x.dtype

        if self.encoding == "direct":
            x_seq = x.unsqueeze(0).expand(self.timesteps, -1, -1)
        else:
            x_seq = encode_spikes(x, timesteps=self.timesteps, mode=self.encoding)

        if state is None:
            mem1 = torch.zeros(bsz, self.h1_dim, device=dev, dtype=dtype)
            mem2 = torch.zeros(bsz, self.h2_dim, device=dev, dtype=dtype)
            v_out = torch.zeros(bsz, self.output_dim, device=dev, dtype=dtype)
        else:
            mem1, mem2, v_out = state

        b1 = self.beta1
        b2 = self.beta2
        bo = self.beta_out
        temp = self.temperature

        spk1_sum = torch.zeros(bsz, self.h1_dim, device=dev, dtype=dtype)
        spk2_sum = torch.zeros(bsz, self.h2_dim, device=dev, dtype=dtype)
        u1_gate_sum = torch.zeros(bsz, self.h1_dim, device=dev, dtype=dtype)
        u2_gate_sum = torch.zeros(bsz, self.h2_dim, device=dev, dtype=dtype)
        in_sum = torch.zeros(bsz, self.input_dim, device=dev, dtype=dtype)
        step_logits = []

        for t in range(self.timesteps):
            xt = x_seq[t]
            mem1 = b1 * mem1 + self.fc1(xt)
            u1 = mem1 - self.thr1
            if self.kwta_frac > 0.0:
                u1 = _apply_soft_kwta(u1, self.kwta_frac)
            spk1 = _FastSigmoidSpike.apply(u1)
            mem1 = mem1 - spk1 * self.thr1

            mem2 = b2 * mem2 + self.fc2(spk1)
            u2 = mem2 - self.thr2
            if self.kwta_frac > 0.0:
                u2 = _apply_soft_kwta(u2, self.kwta_frac)
            spk2 = _FastSigmoidSpike.apply(u2)
            mem2 = mem2 - spk2 * self.thr2

            # Non-spiking leaky membrane-potential readout (eliminates discrete spike-count quantization!)
            v_out = bo * v_out + (1.0 - bo) * self.readout(spk2)
            step_logits.append(v_out / temp)

            in_sum = in_sum + xt
            spk1_sum = spk1_sum + spk1
            spk2_sum = spk2_sum + spk2
            u1_gate_sum = u1_gate_sum + 1.0 / (1.0 + 4.0 * u1.abs()) ** 2
            u2_gate_sum = u2_gate_sum + 1.0 / (1.0 + 4.0 * u2.abs()) ** 2

        logits = step_logits[-1]
        next_state = (mem1.detach(), mem2.detach(), v_out.detach())

        if not return_stats and not return_per_step and not return_state:
            return logits

        out = [logits]
        if return_per_step:
            out.append(torch.stack(step_logits, dim=0))  # [T, B, O]
        if return_state:
            out.append(next_state)
        if return_stats:
            inv_t = 1.0 / float(self.timesteps)
            mr_in = (in_sum * inv_t).detach()
            mr1 = (spk1_sum * inv_t).detach()
            mr2 = (spk2_sum * inv_t).detach()
            out.append({
                "in_rate": float(mr_in.abs().mean().item()),
                "h1_spk_rate": float(mr1.mean().item()),
                "h2_spk_rate": float(mr2.mean().item()),
                "mean_in": mr_in,
                "mean_r1": mr1,
                "mean_r2": mr2,
                "u1_gate": (u1_gate_sum * inv_t).detach(),
                "u2_gate": (u2_gate_sum * inv_t).detach(),
            })
        return tuple(out)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def state_bytes(self, batch_size: int = 1) -> int:
        # Persistent mem1 + mem2 + v_out + adaptive thr1 + thr2 (FP32)
        return (batch_size * (self.h1_dim + self.h2_dim + self.output_dim) + (self.h1_dim + self.h2_dim)) * 4

    def estimate_synops_and_ops(self, stats: dict) -> dict[str, float]:
        t = self.timesteps
        # Direct encoding treats fc1 input as dense continuous MAC-like events on step 0 or full T
        r_in = 1.0 if self.encoding == "direct" else stats["in_rate"]
        r1 = stats["h1_spk_rate"]
        r2 = stats["h2_spk_rate"]
        sop1 = t * self.input_dim * self.h1_dim * r_in
        sop2 = t * self.h1_dim * self.h2_dim * r1
        sop3 = t * self.h2_dim * self.output_dim * r2
        # Count hidden-to-hidden & hidden-to-readout sparsity separately for honest energy accounting
        spike_dense = t * (self.h1_dim * self.h2_dim + self.h2_dim * self.output_dim)
        spike_active = sop2 + sop3
        total_dense = t * (self.input_dim * self.h1_dim + self.h1_dim * self.h2_dim + self.h2_dim * self.output_dim)
        leak_ops = t * (self.h1_dim + self.h2_dim + self.output_dim)
        return {
            "active_sops": float(sop1 + sop2 + sop3),
            "spike_layer_sparsity": float(1.0 - spike_active / max(spike_dense, 1.0)),
            "activation_sparsity": float(1.0 - (sop1 + sop2 + sop3) / max(total_dense, 1.0)),
            "membrane_leak_ops": float(leak_ops),
        }


def train_offline_init_snn_v2(
    model: STILLv2SpikingPredictor,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    pos_weight: float,
    device: str,
    seed: int,
    use_tmc: bool = True,
) -> None:
    """Offline surrogate-gradient BPTT warm-start with TMC per-timestep loss (ICML 2025).

    Strictly separated from online continual learning (which uses ZERO backprop).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.full((model.output_dim,), float(pos_weight), device=dev))
    n = x.shape[0]
    t_steps = model.timesteps
    # Gently increasing temporal supervision weights for TMC diversity
    if t_steps == 1:
        tmc_w = [1.0]
    else:
        raw_w = np.linspace(0.5, 1.0, t_steps)
        tmc_w = (raw_w / raw_w.sum()).tolist()

    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            bx = torch.as_tensor(x[idx], dtype=torch.float32, device=dev)
            by = torch.as_tensor(y[idx], dtype=torch.float32, device=dev)
            if use_tmc:
                _, step_logits = model(bx, state=None, return_per_step=True)
                loss = sum(w * crit(step_logits[ti], by) for ti, w in enumerate(tmc_w))
            else:
                logits = model(bx, state=None)
                loss = crit(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


class STILLv2OnlineAgent:
    """Task-boundary-free online OTTT + metaplasticity + AGMP + replay agent (ZERO backprop)."""

    VALID_MODES = ("frozen", "local_no_replay", "local_replay", "still_v2_full")

    def __init__(
        self,
        model: STILLv2SpikingPredictor,
        mode: str = "still_v2_full",
        device: str = "cpu",
        lr_local: float = 3e-3,
        replay_max_bytes: int = 250_000,
        replay_batch_size: int = 16,
        trace_decay: float = 0.45,
        weight_decay: float = 1e-4,
        weight_clip: float = 2.0,
        pos_weight: float = 1.5,
        plastic_fc1: bool = True,
        feedback_mode: str = "symmetric",  # "symmetric" or "erbp" (fixed random)
        use_metaplasticity: bool = True,
        meta_strength: float = 0.65,
        meta_ema: float = 0.992,
        use_astrocyte_gate: bool = True,
        use_local_rms: bool = True,
        rms_ema: float = 0.96,
        use_homeostasis: bool = False,
        target_rate: float = 0.22,
        homeo_lr: float = 2e-3,
        g_min: float = 0.35,
        seed: int = 0,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Valid: {self.VALID_MODES}")
        self.model = model.to(device)
        self.mode = mode
        self.device = torch.device(device)
        self.lr_local = float(lr_local)
        self.replay_batch_size = int(replay_batch_size)
        self.trace_decay = float(trace_decay)
        self.weight_decay = float(weight_decay)
        self.weight_clip = float(weight_clip)
        self.pos_weight = float(pos_weight)
        self.plastic_fc1 = bool(plastic_fc1)
        self.feedback_mode = feedback_mode
        self.use_metaplasticity = bool(use_metaplasticity) and (mode == "still_v2_full")
        self.meta_strength = float(meta_strength)
        self.meta_ema = float(meta_ema)
        self.use_astrocyte_gate = bool(use_astrocyte_gate) and (mode == "still_v2_full")
        self.use_local_rms = bool(use_local_rms) and (mode != "frozen")
        self.rms_ema = float(rms_ema)
        self.use_homeostasis = bool(use_homeostasis) and (mode != "frozen")
        self.target_rate = float(target_rate)
        self.homeo_lr = float(homeo_lr)

        # Persistent streaming state (reset ONLY at episode boundaries, matching GRU h_stream!)
        self.stream_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        # OTTT neuron-local pre-synaptic weighted spike traces: O(N) bytes = 1,376 B!
        self.a_in = torch.zeros(model.input_dim, device=self.device)
        self.a_h1 = torch.zeros(model.h1_dim, device=self.device)
        self.a_h2 = torch.zeros(model.h2_dim, device=self.device)

        # Optional fixed random feedback matrices for eRBP (TACOS 2024) — bytes explicitly counted!
        g = torch.Generator(device="cpu").manual_seed(seed + 1337)
        self._B_out: torch.Tensor | None = None
        self._B_fc2: torch.Tensor | None = None
        if feedback_mode == "erbp":
            self._B_out = (torch.randn(model.output_dim, model.h2_dim, generator=g) / math.sqrt(model.h2_dim)).to(self.device)
            if self.plastic_fc1:
                self._B_fc2 = (torch.randn(model.h2_dim, model.h1_dim, generator=g) / math.sqrt(model.h1_dim)).to(self.device)

        # Local per-neuron RMS normalization (Adam-like scale invariance, ~1.2 KiB total!)
        self._rms_out = torch.ones(model.output_dim, device=self.device)
        self._rms_h2 = torch.ones(model.h2_dim, device=self.device)
        self._rms_h1 = torch.ones(model.h1_dim, device=self.device)

        # Per-neuron metaplasticity state (CLP-SNN Loihi 2 / TACOS, ~1.2 KiB total!)
        self.nu_out = torch.zeros(model.output_dim, device=self.device)
        self.nu_h2 = torch.zeros(model.h2_dim, device=self.device)
        self.nu_h1 = torch.zeros(model.h1_dim, device=self.device)

        self.replay: ByteTrackedReplayBuffer | None = None
        if mode in ("local_replay", "still_v2_full") and replay_max_bytes >= 460:
            self.replay = ByteTrackedReplayBuffer(
                max_bytes=replay_max_bytes,
                x_dim=model.input_dim,
                y_dim=model.output_dim,
                seed=seed,
            )

        # Soft astrocyte multi-timescale gate (AGMP, Frontiers 2026) with healthy floor g_min=0.35
        self.gate: DualTimescaleNoveltyGate | None = None
        if self.use_astrocyte_gate:
            self.gate = DualTimescaleNoveltyGate(
                alpha_fast=0.15, alpha_slow=0.01, z_threshold=1.5, z_scale=0.9, g_min=g_min, g_max=1.0
            )

        self._step = 0
        self.last_gain = 1.0
        self.last_z = 0.0
        self.last_sparsity = 0.0
        self.last_spike_sparsity = 0.0
        self.last_sops = 0.0
        self.last_leak_ops = 0.0

    def reset_stream_state(self) -> None:
        self.stream_state = None
        self.a_in.zero_()
        self.a_h1.zero_()
        self.a_h2.zero_()

    def total_memory_bytes(self) -> dict[str, int]:
        weights = self.model.param_bytes()
        state = self.model.state_bytes(1)
        replay = self.replay.allocated_bytes if self.replay is not None else 0
        trace_bytes = (self.a_in.numel() + self.a_h1.numel() + self.a_h2.numel()) * 4
        rms_bytes = (self._rms_out.numel() + self._rms_h2.numel() + self._rms_h1.numel()) * 4 if self.use_local_rms else 0
        meta_bytes = (self.nu_out.numel() + self.nu_h2.numel() + self.nu_h1.numel()) * 4 if self.use_metaplasticity else 0
        fb_bytes = 0
        if self._B_out is not None:
            fb_bytes += self._B_out.numel() * 4
        if self._B_fc2 is not None:
            fb_bytes += self._B_fc2.numel() * 4
        gate_bytes = 32 if self.gate is not None else 0
        total_meta = trace_bytes + rms_bytes + meta_bytes + fb_bytes + gate_bytes
        return {
            "weights_bytes": weights,
            "state_bytes": state,
            "replay_bytes": replay,
            "trace_bytes": trace_bytes,
            "metadata_bytes": total_meta,
            "total_bytes": weights + state + replay + total_meta,
        }

    @torch.no_grad()
    def predict_step(self, x_np: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).view(1, -1)
        logits, self.stream_state, stats = self.model(
            x, state=self.stream_state, return_state=True, return_stats=True
        )
        ops = self.model.estimate_synops_and_ops(stats)
        self.last_sparsity = ops["activation_sparsity"]
        self.last_spike_sparsity = ops["spike_layer_sparsity"]
        self.last_sops = ops["active_sops"]
        self.last_leak_ops = ops["membrane_leak_ops"]
        return torch.sigmoid(logits).squeeze(0).cpu().numpy()

    def _meta_scale(self, nu: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if not self.use_metaplasticity:
            return 1.0
        # Activity-dependent synaptic hardening (TACOS eq: exp(-|nu * W|))
        return torch.exp(-(self.meta_strength * nu.unsqueeze(1) * w.abs())).clamp(0.15, 1.0)

    @torch.no_grad()
    def _ottt_local_update(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gain: float,
        update_traces: bool = True,
    ) -> float:
        logits, stats = self.model(x, state=None, return_stats=True)
        probs = torch.sigmoid(logits)
        pw = self.pos_weight
        err = probs * (1.0 + y * (pw - 1.0)) - y * pw  # [B, O]
        loss_val = float(
            torch.mean(
                -(pw * y * torch.log(probs.clamp_min(1e-6)) + (1.0 - y) * torch.log((1.0 - probs).clamp_min(1e-6)))
            ).item()
        )
        bsz = float(x.shape[0])

        pre_in = stats["mean_in"]  # [B, D]
        pre_h1 = stats["mean_r1"]  # [B, h1]
        pre_h2 = stats["mean_r2"]  # [B, h2]

        if update_traces:
            self.a_in.mul_(self.trace_decay).add_(pre_in.mean(dim=0), alpha=(1.0 - self.trace_decay))
            self.a_h1.mul_(self.trace_decay).add_(pre_h1.mean(dim=0), alpha=(1.0 - self.trace_decay))
            self.a_h2.mul_(self.trace_decay).add_(pre_h2.mean(dim=0), alpha=(1.0 - self.trace_decay))
            p_in = self.a_in.unsqueeze(0)
            p_h1 = self.a_h1.unsqueeze(0)
            p_h2 = self.a_h2.unsqueeze(0)
        else:
            p_in, p_h1, p_h2 = pre_in, pre_h1, pre_h2

        # Temperature scaling factor for consistent gradient scale
        inv_temp = float((1.0 / self.model.temperature).item())
        err_s = err * inv_temp

        # Local per-neuron RMS normalization (Adam-like scale invariance at O(N) bytes)
        if self.use_local_rms:
            self._rms_out.mul_(self.rms_ema).add_((err_s ** 2).mean(dim=0), alpha=(1.0 - self.rms_ema))
            sc_out = (self._rms_out.sqrt() + 1e-3).unsqueeze(1)
        else:
            sc_out = 1.0

        # Readout update (layer 3)
        dw_out = -(err_s.T @ p_h2) / (bsz if not update_traces else 1.0)
        if update_traces:
            dw_out = -(err_s.mean(dim=0, keepdim=True).T @ p_h2)
        dw_out = (dw_out / sc_out) * self._meta_scale(self.nu_out, self.model.readout.weight.data)
        db_out = -err_s.mean(dim=0) / (sc_out.squeeze(1) if isinstance(sc_out, torch.Tensor) else 1.0)

        # Hidden layer 2 feedback (symmetric transpose OR fixed random eRBP)
        B_out = self._B_out if self._B_out is not None else self.model.readout.weight.data
        mod_h2 = (err_s @ B_out) * stats["u2_gate"]
        if self.use_local_rms:
            self._rms_h2.mul_(self.rms_ema).add_((mod_h2 ** 2).mean(dim=0), alpha=(1.0 - self.rms_ema))
            sc_h2 = (self._rms_h2.sqrt() + 1e-3).unsqueeze(1)
        else:
            sc_h2 = 1.0
        dw_fc2 = -(mod_h2.mean(dim=0, keepdim=True).T @ p_h1) if update_traces else -(mod_h2.T @ p_h1) / bsz
        dw_fc2 = (dw_fc2 / sc_h2) * self._meta_scale(self.nu_h2, self.model.fc2.weight.data)
        db_fc2 = -mod_h2.mean(dim=0) / (sc_h2.squeeze(1) if isinstance(sc_h2, torch.Tensor) else 1.0)

        lr = self.lr_local * gain
        self.model.readout.weight.data.add_(dw_out, alpha=lr).mul_(1.0 - self.weight_decay).clamp_(-self.weight_clip, self.weight_clip)
        self.model.readout.bias.data.add_(db_out, alpha=lr).clamp_(-3.0, 3.0)
        lr_h2 = lr * 0.50
        self.model.fc2.weight.data.add_(dw_fc2, alpha=lr_h2).mul_(1.0 - self.weight_decay).clamp_(-self.weight_clip, self.weight_clip)
        self.model.fc2.bias.data.add_(db_fc2, alpha=lr_h2).clamp_(-3.0, 3.0)

        # Hidden layer 1 (NOW PLASTIC online via 3-factor local OTTT!)
        if self.plastic_fc1:
            B_fc2 = self._B_fc2 if self._B_fc2 is not None else self.model.fc2.weight.data
            mod_h1 = (mod_h2 @ B_fc2) * stats["u1_gate"]
            if self.use_local_rms:
                self._rms_h1.mul_(self.rms_ema).add_((mod_h1 ** 2).mean(dim=0), alpha=(1.0 - self.rms_ema))
                sc_h1 = (self._rms_h1.sqrt() + 1e-3).unsqueeze(1)
            else:
                sc_h1 = 1.0
            dw_fc1 = -(mod_h1.mean(dim=0, keepdim=True).T @ p_in) if update_traces else -(mod_h1.T @ p_in) / bsz
            dw_fc1 = (dw_fc1 / sc_h1) * self._meta_scale(self.nu_h1, self.model.fc1.weight.data)
            db_fc1 = -mod_h1.mean(dim=0) / (sc_h1.squeeze(1) if isinstance(sc_h1, torch.Tensor) else 1.0)
            lr_h1 = lr * 0.30
            self.model.fc1.weight.data.add_(dw_fc1, alpha=lr_h1).mul_(1.0 - self.weight_decay).clamp_(-self.weight_clip, self.weight_clip)
            self.model.fc1.bias.data.add_(db_fc1, alpha=lr_h1).clamp_(-3.0, 3.0)

        # Update per-neuron metaplasticity state from smoothed activity importance (zero task IDs)
        if self.use_metaplasticity:
            self.nu_out.mul_(self.meta_ema).add_(err_s.abs().mean(dim=0).clamp(0.0, 2.0), alpha=(1.0 - self.meta_ema))
            self.nu_h2.mul_(self.meta_ema).add_(pre_h2.mean(dim=0), alpha=(1.0 - self.meta_ema))
            self.nu_h1.mul_(self.meta_ema).add_(pre_h1.mean(dim=0), alpha=(1.0 - self.meta_ema))

        if self.use_homeostasis:
            self.model.thr1.add_(self.homeo_lr * (pre_h1.mean(dim=0) - self.target_rate)).clamp_(0.35, 2.5)
            self.model.thr2.add_(self.homeo_lr * (pre_h2.mean(dim=0) - self.target_rate)).clamp_(0.35, 2.5)

        return loss_val

    @torch.no_grad()
    def adapt_step(self, x_past: np.ndarray, y_past: np.ndarray) -> float:
        self._step += 1
        if self.mode == "frozen":
            return 0.0

        self.model.eval()
        xp = torch.as_tensor(x_past, dtype=torch.float32, device=self.device).view(1, -1)
        yp = torch.as_tensor(y_past, dtype=torch.float32, device=self.device).view(1, -1)

        logits_pre = self.model(xp, state=None)
        probs_pre = torch.sigmoid(logits_pre)
        pre_loss = float(
            torch.mean(
                -(self.pos_weight * yp * torch.log(probs_pre.clamp_min(1e-6))
                  + (1.0 - yp) * torch.log((1.0 - probs_pre).clamp_min(1e-6)))
            ).item()
        )

        gain = 1.0
        if self.gate is not None:
            gain, z = self.gate.update(pre_loss)
            self.last_gain = gain
            self.last_z = z

        loss_live = self._ottt_local_update(xp, yp, gain=gain, update_traces=True)

        if self.replay is not None:
            if len(self.replay) >= 4:
                bx, by = self.replay.sample(min(self.replay_batch_size, len(self.replay)))
                bxt = torch.as_tensor(bx, dtype=torch.float32, device=self.device)
                byt = torch.as_tensor(by, dtype=torch.float32, device=self.device)
                self._ottt_local_update(bxt, byt, gain=0.5 * (gain + 0.6), update_traces=False)
            self.replay.add(x_past, y_past, step=self._step, score=pre_loss)

        return loss_live


@torch.no_grad()
def evaluate_stream_snn_v2(
    model: STILLv2SpikingPredictor,
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    ep_starts: np.ndarray | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Evaluate STILL v2 strictly frozen WITH persistent streaming state (exact parity with GRU eval!)."""
    model.eval()
    dev = torch.device(device)
    n = x_seq.shape[0]
    preds = np.zeros((n, model.output_dim), dtype=np.float32)
    starts = set(ep_starts.tolist()) if ep_starts is not None else {0}
    state = None
    sops, leaks, spars, spk_spars = [], [], [], []
    for i in range(n):
        if i in starts:
            state = None
        xt = torch.as_tensor(x_seq[i], dtype=torch.float32, device=dev).view(1, -1)
        logits, state, stats = model(xt, state=state, return_state=True, return_stats=True)
        preds[i] = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        ops = model.estimate_synops_and_ops(stats)
        sops.append(ops["active_sops"])
        leaks.append(ops["membrane_leak_ops"])
        spars.append(ops["activation_sparsity"])
        spk_spars.append(ops["spike_layer_sparsity"])
    return y_seq, preds, {
        "active_sops": float(np.mean(sops)),
        "membrane_leak_ops": float(np.mean(leaks)),
        "activation_sparsity": float(np.mean(spars)),
        "spike_layer_sparsity": float(np.mean(spk_spars)),
    }
