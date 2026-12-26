"""Parameter-matched GRU short-horizon collision-risk predictor (Branch B)."""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn

from still_ml.common.novelty import DualTimescaleNoveltyGate
from still_ml.common.replay import ByteTrackedReplayBuffer


class GRURiskPredictor(nn.Module):
    """Compact streaming GRU predictor mapping x_t (76) -> 36 risk logits (12 sectors x 3 horizons)."""

    def __init__(
        self,
        input_dim: int = 76,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        output_dim: int = 36,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)

        self.in_proj = nn.Linear(input_dim, embed_dim)
        self.act = nn.SiLU()
        self.gru = nn.GRU(input_size=embed_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts [B, T, D] or [B, D]. Returns (logits matching input rank, h_next)."""
        squeeze = False
        if x.ndim == 2:
            x = x.unsqueeze(1)
            squeeze = True
        z = self.act(self.in_proj(x))
        out, h_next = self.gru(z, h)
        logits = self.head(out)
        if squeeze:
            logits = logits.squeeze(1)
        return logits, h_next

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def state_bytes(self, batch_size: int = 1) -> int:
        # Streaming GRU hidden state float32 bytes
        return batch_size * self.hidden_dim * 4

    def estimate_macs_per_step(self) -> int:
        """Exact dense MACs for one batch-size-1 timestep."""
        in_macs = self.input_dim * self.embed_dim
        gru_macs = 3 * (self.embed_dim * self.hidden_dim + self.hidden_dim * self.hidden_dim)
        head_macs = self.hidden_dim * self.output_dim
        return in_macs + gru_macs + head_macs


class OnlineGRUAgent:
    """Task-boundary-free continual-learning wrapper for Branch B (B2, B3, B4, B4_gated, B4_ewc)."""

    VALID_MODES = ("frozen", "online_ft", "online_replay", "online_replay_gated", "online_ewc")

    def __init__(
        self,
        model: GRURiskPredictor,
        mode: str = "online_replay",
        device: str = "cpu",
        lr: float = 1e-3,
        replay_max_bytes: int = 262_144,
        replay_batch_size: int = 16,
        ewc_lambda: float = 20.0,
        ewc_gamma: float = 0.995,
        pos_weight: float = 3.0,
        seed: int = 0,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Valid: {self.VALID_MODES}")
        self.model = model.to(device)
        self.mode = mode
        self.device = torch.device(device)
        self.base_lr = float(lr)
        self.replay_batch_size = int(replay_batch_size)
        self.ewc_lambda = float(ewc_lambda)
        self.ewc_gamma = float(ewc_gamma)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.full((model.output_dim,), float(pos_weight), device=self.device)
        )

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.base_lr)
        self.h_stream: torch.Tensor | None = None

        self.replay: ByteTrackedReplayBuffer | None = None
        if mode in ("online_replay", "online_replay_gated"):
            self.replay = ByteTrackedReplayBuffer(
                max_bytes=replay_max_bytes,
                x_dim=model.input_dim,
                y_dim=model.output_dim,
                seed=seed,
            )

        self.gate: DualTimescaleNoveltyGate | None = None
        if mode == "online_replay_gated":
            self.gate = DualTimescaleNoveltyGate(
                alpha_fast=0.15, alpha_slow=0.01, z_threshold=1.5, z_scale=0.8, g_min=0.1, g_max=1.0
            )

        # Online EWC state (counted explicitly in total_memory_bytes!)
        self._fisher: dict[str, torch.Tensor] = {}
        self._anchor: dict[str, torch.Tensor] = {}
        if mode == "online_ewc":
            for name, p in self.model.named_parameters():
                self._fisher[name] = torch.zeros_like(p.data)
                self._anchor[name] = p.data.clone()

        self._step = 0
        self.last_gain = 1.0
        self.last_z = 0.0

    def reset_stream_state(self) -> None:
        self.h_stream = None

    def total_memory_bytes(self, include_optimizer: bool = False) -> dict[str, int]:
        weights = self.model.param_bytes()
        state = self.model.state_bytes(1)
        replay = self.replay.allocated_bytes if self.replay is not None else 0
        ewc_meta = sum(t.numel() * t.element_size() for t in self._fisher.values()) + sum(
            t.numel() * t.element_size() for t in self._anchor.values()
        )
        gate_meta = 32 if self.gate is not None else 0  # scalars
        opt_bytes = 2 * weights if isinstance(self.optimizer, torch.optim.Adam) else 0
        total = weights + state + replay + ewc_meta + gate_meta + (opt_bytes if include_optimizer else 0)
        return {
            "weights_bytes": weights,
            "state_bytes": state,
            "replay_bytes": replay,
            "metadata_bytes": ewc_meta + gate_meta,
            "optimizer_bytes": opt_bytes,
            "total_persistent_bytes": weights + state + replay + ewc_meta + gate_meta + opt_bytes,
            "total_bytes": total,
        }

    @torch.no_grad()
    def predict_step(self, x_np: np.ndarray) -> np.ndarray:
        """Causal single-step streaming prediction returning risk probabilities [output_dim]."""
        self.model.eval()
        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).view(1, -1)
        logits, self.h_stream = self.model(x, self.h_stream)
        return torch.sigmoid(logits).squeeze(0).cpu().numpy()

    def adapt_step(self, x_past: np.ndarray, y_past: np.ndarray) -> float:
        """Delayed self-supervised online update (ZERO task IDs or boundaries)."""
        self._step += 1
        if self.mode == "frozen":
            return 0.0

        self.model.train()
        xp = torch.as_tensor(x_past, dtype=torch.float32, device=self.device).view(1, -1)
        yp = torch.as_tensor(y_past, dtype=torch.float32, device=self.device).view(1, -1)

        # Evaluate current prediction loss (without mutating live stream hidden state)
        logits_live, _ = self.model(xp, None)
        loss_live = self.criterion(logits_live, yp)
        loss_val = float(loss_live.detach().item())

        gain = 1.0
        if self.gate is not None:
            gain, z = self.gate.update(loss_val)
            self.last_gain = gain
            self.last_z = z
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.base_lr * gain

        total_loss = loss_live

        if self.replay is not None:
            if len(self.replay) >= 4:
                bx, by = self.replay.sample(min(self.replay_batch_size, len(self.replay)))
                bxt = torch.as_tensor(bx, dtype=torch.float32, device=self.device)
                byt = torch.as_tensor(by, dtype=torch.float32, device=self.device)
                logits_rep, _ = self.model(bxt, None)
                total_loss = 0.5 * loss_live + 0.5 * self.criterion(logits_rep, byt)
            self.replay.add(x_past, y_past, step=self._step, score=loss_val)

        if self.mode == "online_ewc":
            ewc_pen = torch.tensor(0.0, device=self.device)
            for name, p in self.model.named_parameters():
                ewc_pen = ewc_pen + (self._fisher[name] * (p - self._anchor[name]) ** 2).sum()
            total_loss = total_loss + 0.5 * self.ewc_lambda * ewc_pen

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
        self.optimizer.step()

        if self.mode == "online_ewc":
            # Online diagonal Fisher EMA update (no task boundary oracle!)
            for name, p in self.model.named_parameters():
                if p.grad is not None:
                    self._fisher[name].mul_(self.ewc_gamma).add_(p.grad.detach() ** 2, alpha=(1.0 - self.ewc_gamma))
                    self._anchor[name].lerp_(p.data, 1.0 - self.ewc_gamma)

        return float(total_loss.detach().item())

    def snapshot(self) -> dict:
        return copy.deepcopy(self.model.state_dict())


@torch.no_grad()
def evaluate_stream_gru(
    model: GRURiskPredictor,
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    ep_starts: np.ndarray | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a GRU strictly frozen over episode sequences (resets h at episode starts)."""
    model.eval()
    dev = torch.device(device)
    n = x_seq.shape[0]
    preds = np.zeros((n, model.output_dim), dtype=np.float32)
    starts = set(ep_starts.tolist()) if ep_starts is not None else {0}
    h: torch.Tensor | None = None
    for i in range(n):
        if i in starts:
            h = None
        xt = torch.as_tensor(x_seq[i], dtype=torch.float32, device=dev).view(1, -1)
        logits, h = model(xt, h)
        preds[i] = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    return y_seq, preds
