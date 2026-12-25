"""Parameter-matched LIF SNN with online 3-factor local plasticity (Branch A: STILL).

Clear separation of learning phases (scientific honesty):
  - Offline initialization: surrogate-gradient BPTT on Stage 0 (optional warm-start).
  - Online continual learning (B6/B7/B8): ZERO backpropagation. Strictly local
    eligibility traces modulated by delayed self-supervised prediction error,
    optional homeostatic threshold adaptation, byte-tracked reservoir replay,
    and dual-timescale novelty gating.
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn

from still_ml.common.novelty import DualTimescaleNoveltyGate
from still_ml.common.replay import ByteTrackedReplayBuffer


def encode_spikes(x: torch.Tensor, timesteps: int = 8, mode: str = "delta_rate") -> torch.Tensor:
    """Convert normalized feature vector x [B, D] into spike-like input tensor [T, B, D].

    Modes:
      - 'rate'       : deterministic/sigma-delta rate accumulation over T steps on |x|
      - 'delta_rate' : signed integrate-and-fire encoder preserving sign of delta-LiDAR & vel
      - 'direct'     : constant current injection over T steps (modern direct-input SNN baseline)
    """
    if mode == "direct":
        return x.unsqueeze(0).expand(timesteps, -1, -1)

    if mode not in ("rate", "delta_rate"):
        raise ValueError(f"Unknown spike encoding mode: {mode}")

    # Deterministic sigma-delta spike encoding (reproducible, zero RNG variance per step)
    acc = torch.zeros_like(x)
    out = []
    mag = x if mode == "delta_rate" else torch.clamp(x, 0.0, 1.0)
    for _ in range(timesteps):
        acc = acc + mag
        pos = (acc >= 1.0).to(x.dtype)
        neg = (acc <= -1.0).to(x.dtype) if mode == "delta_rate" else torch.zeros_like(x)
        spk = pos - neg
        acc = acc - spk
        out.append(spk)
    return torch.stack(out, dim=0)


class _FastSigmoidSpike(torch.autograd.Function):
    """Differentiable surrogate spike ONLY used during offline warm-start init."""

    @staticmethod
    def forward(ctx, mem_minus_thr: torch.Tensor, slope: float = 10.0) -> torch.Tensor:
        ctx.save_for_backward(mem_minus_thr)
        ctx.slope = slope
        return (mem_minus_thr >= 0.0).to(mem_minus_thr.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        sg = 1.0 / (1.0 + ctx.slope * x.abs()) ** 2
        return grad_output * sg, None


class STILLSpikingPredictor(nn.Module):
    """Compact 2-hidden-layer LIF SNN matched in parameter count to GRURiskPredictor (~33.6k vs 32.2k)."""

    def __init__(
        self,
        input_dim: int = 76,
        h1_dim: int = 160,
        h2_dim: int = 108,
        output_dim: int = 36,
        timesteps: int = 8,
        beta: float = 0.85,
        encoding: str = "delta_rate",
        threshold_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.h1_dim = int(h1_dim)
        self.h2_dim = int(h2_dim)
        self.output_dim = int(output_dim)
        self.timesteps = int(timesteps)
        self.beta = float(beta)
        self.encoding = encoding

        self.fc1 = nn.Linear(input_dim, h1_dim)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.readout = nn.Linear(h2_dim, output_dim)

        # Homeostatic firing thresholds (buffers, NOT trained by backprop; counted in state_bytes)
        self.register_buffer("thr1", torch.full((h1_dim,), float(threshold_init)))
        self.register_buffer("thr2", torch.full((h2_dim,), float(threshold_init)))

    def forward(self, x: torch.Tensor, return_stats: bool = False):
        """Run T spiking timesteps for input x [B, D] -> averaged readout logits [B, output_dim]."""
        spk_in = encode_spikes(x, timesteps=self.timesteps, mode=self.encoding)
        bsz = x.shape[0]
        dev = x.device
        dtype = x.dtype

        mem1 = torch.zeros(bsz, self.h1_dim, device=dev, dtype=dtype)
        mem2 = torch.zeros(bsz, self.h2_dim, device=dev, dtype=dtype)
        out_acc = torch.zeros(bsz, self.output_dim, device=dev, dtype=dtype)

        spk1_sum = torch.zeros(bsz, self.h1_dim, device=dev, dtype=dtype)
        spk2_sum = torch.zeros(bsz, self.h2_dim, device=dev, dtype=dtype)
        s1_in_trace = torch.zeros(bsz, self.h1_dim, device=dev, dtype=dtype)
        last_u2_gate = torch.zeros(bsz, self.h2_dim, device=dev, dtype=dtype)

        for t in range(self.timesteps):
            cur1 = self.fc1(spk_in[t])
            mem1 = self.beta * mem1 + cur1
            spk1 = _FastSigmoidSpike.apply(mem1 - self.thr1)
            mem1 = mem1 - spk1 * self.thr1

            cur2 = self.fc2(spk1)
            mem2 = self.beta * mem2 + cur2
            u2 = mem2 - self.thr2
            spk2 = _FastSigmoidSpike.apply(u2)
            mem2 = mem2 - spk2 * self.thr2

            out_acc = out_acc + self.readout(spk2)
            spk1_sum = spk1_sum + spk1
            spk2_sum = spk2_sum + spk2
            s1_in_trace = self.beta * s1_in_trace + spk1
            last_u2_gate = last_u2_gate + 1.0 / (1.0 + 4.0 * u2.abs()) ** 2

        logits = out_acc / float(self.timesteps)
        if not return_stats:
            return logits

        mean_r1 = spk1_sum / float(self.timesteps)
        mean_r2 = spk2_sum / float(self.timesteps)
        stats = {
            "in_spk_rate": float(spk_in.detach().abs().mean().item()),
            "h1_spk_rate": float(mean_r1.detach().mean().item()),
            "h2_spk_rate": float(mean_r2.detach().mean().item()),
            "mean_r1": mean_r1.detach(),
            "mean_r2": mean_r2.detach(),
            "s1_trace": (s1_in_trace / float(self.timesteps)).detach(),
            "u2_gate": (last_u2_gate / float(self.timesteps)).detach(),
        }
        return logits, stats

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def state_bytes(self, batch_size: int = 1) -> int:
        # Membranes (h1+h2) + homeostatic thresholds (h1+h2)
        return (batch_size * (self.h1_dim + self.h2_dim) + (self.h1_dim + self.h2_dim)) * 4

    def estimate_synops_and_ops(self, stats: dict) -> dict[str, float]:
        """Count active spike-triggered SOPs AND membrane-leak updates per sample."""
        t = self.timesteps
        r_in = stats["in_spk_rate"]
        r1 = stats["h1_spk_rate"]
        r2 = stats["h2_spk_rate"]
        sop1 = t * self.input_dim * self.h1_dim * r_in
        sop2 = t * self.h1_dim * self.h2_dim * r1
        sop3 = t * self.h2_dim * self.output_dim * r2
        leak_ops = t * (self.h1_dim + self.h2_dim)
        total_dense = t * (self.input_dim * self.h1_dim + self.h1_dim * self.h2_dim + self.h2_dim * self.output_dim)
        sparsity = 1.0 - ((sop1 + sop2 + sop3) / max(total_dense, 1.0))
        return {
            "active_sops": float(sop1 + sop2 + sop3),
            "membrane_leak_ops": float(leak_ops),
            "activation_sparsity": float(sparsity),
        }


class STILLOnlineAgent:
    """Task-boundary-free online local-plasticity SNN agent (B5, B6, B7, B8).

    NO backpropagation is called inside adapt_step(). All online updates use
    local pre/post eligibility traces modulated by delayed self-supervised
    prediction error, optional homeostatic threshold adaptation, byte-tracked
    experience replay, and dual-timescale novelty gating.
    """

    VALID_MODES = ("frozen", "local_no_replay", "local_replay", "still_full")

    def __init__(
        self,
        model: STILLSpikingPredictor,
        mode: str = "still_full",
        device: str = "cpu",
        lr_local: float = 4e-3,
        replay_max_bytes: int = 262_144,
        replay_batch_size: int = 16,
        trace_decay: float = 0.5,
        weight_decay: float = 1e-4,
        weight_clip: float = 2.0,
        pos_weight: float = 3.0,
        use_homeostasis: bool = True,
        target_rate: float = 0.12,
        homeo_lr: float = 5e-3,
        novelty_source: str = "loss",  # "loss" or "spike_rate"
        plastic_hidden: bool = True,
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
        self.use_homeostasis = bool(use_homeostasis) and (mode != "frozen")
        self.target_rate = float(target_rate)
        self.homeo_lr = float(homeo_lr)
        self.novelty_source = novelty_source
        self.plastic_hidden = bool(plastic_hidden)

        # Explicit local eligibility traces (bytes counted in total_memory_bytes!)
        self.e_out = torch.zeros_like(self.model.readout.weight.data)
        self.e_fc2 = torch.zeros_like(self.model.fc2.weight.data) if self.plastic_hidden else None

        self.replay: ByteTrackedReplayBuffer | None = None
        if mode in ("local_replay", "still_full"):
            self.replay = ByteTrackedReplayBuffer(
                max_bytes=replay_max_bytes,
                x_dim=model.input_dim,
                y_dim=model.output_dim,
                seed=seed,
            )

        self.gate: DualTimescaleNoveltyGate | None = None
        if mode == "still_full":
            self.gate = DualTimescaleNoveltyGate(
                alpha_fast=0.15, alpha_slow=0.01, z_threshold=1.5, z_scale=0.8, g_min=0.1, g_max=1.0
            )

        self._step = 0
        self.last_gain = 1.0
        self.last_z = 0.0
        self.last_sparsity = 0.0
        self.last_sops = 0.0
        self.last_leak_ops = 0.0

    def reset_stream_state(self) -> None:
        self.e_out.zero_()
        if self.e_fc2 is not None:
            self.e_fc2.zero_()

    def total_memory_bytes(self) -> dict[str, int]:
        weights = self.model.param_bytes()
        state = self.model.state_bytes(1)
        replay = self.replay.allocated_bytes if self.replay is not None else 0
        trace_bytes = self.e_out.numel() * self.e_out.element_size()
        if self.e_fc2 is not None:
            trace_bytes += self.e_fc2.numel() * self.e_fc2.element_size()
        gate_bytes = 32 if self.gate is not None else 0
        return {
            "weights_bytes": weights,
            "state_bytes": state,
            "replay_bytes": replay,
            "metadata_bytes": trace_bytes + gate_bytes,
            "total_bytes": weights + state + replay + trace_bytes + gate_bytes,
        }

    @torch.no_grad()
    def predict_step(self, x_np: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).view(1, -1)
        logits, stats = self.model(x, return_stats=True)
        ops = self.model.estimate_synops_and_ops(stats)
        self.last_sparsity = ops["activation_sparsity"]
        self.last_sops = ops["active_sops"]
        self.last_leak_ops = ops["membrane_leak_ops"]
        return torch.sigmoid(logits).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def _local_update_batch(self, x: torch.Tensor, y: torch.Tensor, gain: float, update_traces: bool = True) -> float:
        """Strictly gradient-free 3-factor local update on batch (x [B,D], y [B,O])."""
        logits, stats = self.model(x, return_stats=True)
        probs = torch.sigmoid(logits)
        # Class-balanced BCE gradient signal dL/dlogit (NO autograd graph built!)
        pw = self.pos_weight
        err = (probs * (1.0 + y * (pw - 1.0)) - y * pw)  # [B, O]
        loss_val = float(
            torch.mean(
                -(pw * y * torch.log(probs.clamp_min(1e-6)) + (1.0 - y) * torch.log((1.0 - probs).clamp_min(1e-6)))
            ).item()
        )

        r2 = stats["mean_r2"]  # [B, h2]
        bsz = float(x.shape[0])
        dw_out = -(err.T @ r2) / bsz  # [O, h2]
        db_out = -err.mean(dim=0)

        if update_traces:
            self.e_out.mul_(self.trace_decay).add_(dw_out, alpha=(1.0 - self.trace_decay))
            step_out = self.e_out
        else:
            step_out = dw_out

        lr = self.lr_local * gain
        self.model.readout.weight.data.add_(step_out, alpha=lr).mul_(1.0 - self.weight_decay).clamp_(
            -self.weight_clip, self.weight_clip
        )
        self.model.readout.bias.data.add_(db_out, alpha=lr).clamp_(-3.0, 3.0)

        if self.plastic_hidden and self.e_fc2 is not None:
            # Broadcast 3rd factor back via readout transpose (feedback-alignment / local 3-factor e-prop)
            mod_h2 = (err @ self.model.readout.weight.data) * stats["u2_gate"]  # [B, h2]
            dw_fc2 = -(mod_h2.T @ stats["s1_trace"]) / bsz  # [h2, h1]
            db_fc2 = -mod_h2.mean(dim=0)
            if update_traces:
                self.e_fc2.mul_(self.trace_decay).add_(dw_fc2, alpha=(1.0 - self.trace_decay))
                step_fc2 = self.e_fc2
            else:
                step_fc2 = dw_fc2
            lr_h = lr * 0.35
            self.model.fc2.weight.data.add_(step_fc2, alpha=lr_h).mul_(1.0 - self.weight_decay).clamp_(
                -self.weight_clip, self.weight_clip
            )
            self.model.fc2.bias.data.add_(db_fc2, alpha=lr_h).clamp_(-3.0, 3.0)

        if self.use_homeostasis:
            r1_mean = stats["mean_r1"].mean(dim=0)
            r2_mean = stats["mean_r2"].mean(dim=0)
            self.model.thr1.add_(self.homeo_lr * (r1_mean - self.target_rate)).clamp_(0.3, 2.5)
            self.model.thr2.add_(self.homeo_lr * (r2_mean - self.target_rate)).clamp_(0.3, 2.5)

        return loss_val

    @torch.no_grad()
    def adapt_step(self, x_past: np.ndarray, y_past: np.ndarray) -> float:
        self._step += 1
        if self.mode == "frozen":
            return 0.0

        self.model.eval()
        xp = torch.as_tensor(x_past, dtype=torch.float32, device=self.device).view(1, -1)
        yp = torch.as_tensor(y_past, dtype=torch.float32, device=self.device).view(1, -1)

        # Compute pre-update novelty signal (loss OR intrinsic spike-rate shift)
        logits_pre, stats_pre = self.model(xp, return_stats=True)
        probs_pre = torch.sigmoid(logits_pre)
        pre_loss = float(
            torch.mean(
                -(self.pos_weight * yp * torch.log(probs_pre.clamp_min(1e-6))
                  + (1.0 - yp) * torch.log((1.0 - probs_pre).clamp_min(1e-6)))
            ).item()
        )

        gain = 1.0
        if self.gate is not None:
            sig = pre_loss if self.novelty_source == "loss" else abs(stats_pre["h2_spk_rate"] - self.target_rate)
            gain, z = self.gate.update(sig)
            self.last_gain = gain
            self.last_z = z

        loss_live = self._local_update_batch(xp, yp, gain=gain, update_traces=True)

        if self.replay is not None:
            if len(self.replay) >= 4:
                bx, by = self.replay.sample(min(self.replay_batch_size, len(self.replay)))
                bxt = torch.as_tensor(bx, dtype=torch.float32, device=self.device)
                byt = torch.as_tensor(by, dtype=torch.float32, device=self.device)
                # Replay uses uniform gentle step without corrupting streaming trace
                self._local_update_batch(bxt, byt, gain=0.5 * (gain + 0.5), update_traces=False)
            self.replay.add(x_past, y_past, step=self._step, score=pre_loss)

        return loss_live


@torch.no_grad()
def evaluate_stream_snn(
    model: STILLSpikingPredictor,
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    device: str = "cpu",
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Evaluate a frozen SNN over eval sequences and return (y_true, y_pred, mean_ops)."""
    model.eval()
    dev = torch.device(device)
    n = x_seq.shape[0]
    preds = np.zeros((n, model.output_dim), dtype=np.float32)
    sops, leaks, spars = [], [], []
    for i in range(0, n, batch_size):
        bx = torch.as_tensor(x_seq[i : i + batch_size], dtype=torch.float32, device=dev)
        logits, stats = model(bx, return_stats=True)
        preds[i : i + batch_size] = torch.sigmoid(logits).cpu().numpy()
        ops = model.estimate_synops_and_ops(stats)
        sops.append(ops["active_sops"])
        leaks.append(ops["membrane_leak_ops"])
        spars.append(ops["activation_sparsity"])
    return y_seq, preds, {
        "active_sops": float(np.mean(sops)),
        "membrane_leak_ops": float(np.mean(leaks)),
        "activation_sparsity": float(np.mean(spars)),
    }
