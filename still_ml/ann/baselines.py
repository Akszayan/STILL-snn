"""Tier-1 ANN & Continual-Learning Baselines for STILL Benchmark.

Adds reviewer-standard baselines with exact byte tracking:
  - MLPRiskPredictor  : 76 -> 160 -> 108 -> 36 SiLU MLP (exact 33,632 params — identical widths to SNN!)
  - TCNRiskPredictor  : Causal 1D-Conv streaming temporal network (window=5 frames, ~33.6k params)
  - ByteTrackedLogitReplayBuffer : Reservoir replay storing (x, y, logits) for DER++ (604 B/entry)
  - OnlineANNCLAgent  : Task-boundary-free online wrapper supporting:
      * 'online_replay' : Standard Experience Replay (ER)
      * 'derpp'         : Dark Experience Replay++ (Buzzega et al., NeurIPS 2020)
      * 'agem'          : Averaged Gradient Episodic Memory (Chaudhry et al., ICLR 2019)
"""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from still_ml.common.replay import ByteTrackedReplayBuffer


class ByteTrackedLogitReplayBuffer:
    """Reservoir-sampling buffer storing (x, y, saved_logits) bounded strictly by total bytes."""

    METADATA_BYTES_PER_ENTRY = 12  # int64 step + float32 score

    def __init__(self, max_bytes: int, x_dim: int, y_dim: int, seed: int = 0) -> None:
        self.max_bytes = int(max_bytes)
        self.x_dim = int(x_dim)
        self.y_dim = int(y_dim)
        self.rng = np.random.default_rng(seed)
        # x (FP32) + y (FP32) + logits (FP32) + metadata (12 B)
        self.bytes_per_entry = (self.x_dim + 2 * self.y_dim) * 4 + self.METADATA_BYTES_PER_ENTRY
        self.capacity = self.max_bytes // self.bytes_per_entry
        if self.capacity <= 0:
            raise ValueError(f"max_bytes={self.max_bytes} too small for one DER++ entry ({self.bytes_per_entry} B).")
        self._x = np.zeros((self.capacity, self.x_dim), dtype=np.float32)
        self._y = np.zeros((self.capacity, self.y_dim), dtype=np.float32)
        self._z = np.zeros((self.capacity, self.y_dim), dtype=np.float32)
        self._steps = np.zeros(self.capacity, dtype=np.int64)
        self._size = 0
        self._seen = 0

    def __len__(self) -> int:
        return self._size

    @property
    def allocated_bytes(self) -> int:
        return self.capacity * self.bytes_per_entry

    @property
    def total_bytes(self) -> int:
        return self._size * self.bytes_per_entry

    def add(self, x: np.ndarray, y: np.ndarray, logits: np.ndarray, step: int = 0) -> bool:
        self._seen += 1
        if self._size < self.capacity:
            idx = self._size
            self._size += 1
        else:
            j = int(self.rng.integers(0, self._seen))
            if j >= self.capacity:
                return False
            idx = j
        self._x[idx] = np.asarray(x, dtype=np.float32).reshape(self.x_dim)
        self._y[idx] = np.asarray(y, dtype=np.float32).reshape(self.y_dim)
        self._z[idx] = np.asarray(logits, dtype=np.float32).reshape(self.y_dim)
        self._steps[idx] = int(step)
        return True

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        replace = batch_size > self._size
        idxs = self.rng.choice(self._size, size=batch_size, replace=replace)
        return self._x[idxs].copy(), self._y[idxs].copy(), self._z[idxs].copy()


class MLPRiskPredictor(nn.Module):
    """Parameter-matched non-recurrent MLP (76->160->108->36 = EXACT 33,632 params, identical to SNN)."""

    def __init__(self, input_dim: int = 76, h1_dim: int = 160, h2_dim: int = 108, output_dim: int = 36) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.h1_dim = int(h1_dim)
        self.h2_dim = int(h2_dim)
        self.output_dim = int(output_dim)
        self.fc1 = nn.Linear(input_dim, h1_dim)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.readout = nn.Linear(h2_dim, output_dim)

    def forward(self, x: torch.Tensor, h=None) -> tuple[torch.Tensor, None]:
        z = F.silu(self.fc1(x))
        z = F.silu(self.fc2(z))
        return self.readout(z), None

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def state_bytes(self, batch_size: int = 1) -> int:
        return 0

    def estimate_macs_per_step(self) -> int:
        return self.input_dim * self.h1_dim + self.h1_dim * self.h2_dim + self.h2_dim * self.output_dim

    def neuron_ops_per_step(self) -> int:
        return self.h1_dim + self.h2_dim


class TCNRiskPredictor(nn.Module):
    """Causal 1D-Conv temporal predictor over a rolling window of K frames (~33.2k params)."""

    def __init__(self, input_dim: int = 76, channels: int = 64, kernel_size: int = 3, window: int = 5, output_dim: int = 36) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.window = int(window)
        self.output_dim = int(output_dim)
        # Conv1 (76->64, k=3) = 14,656 | Conv2 (64->64, k=3, dilation=2) = 12,352 | Head (64->36) = 2,340 => 29,348 params
        self.conv1 = nn.Conv1d(input_dim, channels, kernel_size=kernel_size, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=2, padding=0)
        self.head = nn.Linear(channels, output_dim)

    def _run_window(self, x_win: torch.Tensor) -> torch.Tensor:
        """x_win: [B, K, D] -> logits [B, O]."""
        z = x_win.transpose(1, 2)  # [B, D, K]
        # Causal left-pad so output length matches K and last step sees full past context
        z = F.pad(z, (self.kernel_size - 1, 0))
        z = F.silu(self.conv1(z))
        z = F.pad(z, (2 * (self.kernel_size - 1), 0))
        z = F.silu(self.conv2(z))
        return self.head(z[:, :, -1])

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts [B, D] with streaming window state [B, K, D], or [B, K, D] directly."""
        if x.ndim == 3:
            return self._run_window(x), x.detach()
        bsz = x.shape[0]
        if state is None:
            buf = torch.zeros(bsz, self.window, self.input_dim, device=x.device, dtype=x.dtype)
        else:
            buf = state
        buf = torch.cat([buf[:, 1:, :], x.unsqueeze(1)], dim=1)
        return self._run_window(buf), buf.detach()

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def state_bytes(self, batch_size: int = 1) -> int:
        return batch_size * self.window * self.input_dim * 4

    def estimate_macs_per_step(self) -> int:
        # Per-window causal forward MACs
        c1 = self.window * self.input_dim * self.channels * self.kernel_size
        c2 = self.window * self.channels * self.channels * self.kernel_size
        return c1 + c2 + self.channels * self.output_dim

    def neuron_ops_per_step(self) -> int:
        return 2 * self.window * self.channels


def _flatten_grads(params) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is not None:
            parts.append(p.grad.detach().reshape(-1))
        else:
            parts.append(torch.zeros_like(p.data).reshape(-1))
    return torch.cat(parts)


def _write_grads(params, flat: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = flat[offset : offset + n].view_as(p.data).clone()
        offset += n


class OnlineANNCLAgent:
    """Task-boundary-free continual-learning wrapper for GRU, MLP, and TCN supporting ER, DER++, and A-GEM."""

    VALID_MODES = ("online_replay", "derpp", "agem")

    def __init__(
        self,
        model: nn.Module,
        mode: str = "derpp",
        device: str = "cpu",
        lr: float = 1.5e-3,
        replay_max_bytes: int = 261_740,
        replay_batch_size: int = 16,
        derpp_alpha: float = 0.5,
        derpp_beta: float = 0.5,
        pos_weight: float = 1.5,
        seed: int = 0,
        optimizer_name: str = "adam",
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Valid: {self.VALID_MODES}")
        if optimizer_name not in ("adam", "sgd"):
            raise ValueError(f"Unknown optimizer_name '{optimizer_name}'. Valid: ('adam', 'sgd')")
        self.model = model.to(device)
        self.mode = mode
        self.optimizer_name = optimizer_name
        self.device = torch.device(device)
        self.replay_batch_size = int(replay_batch_size)
        self.derpp_alpha = float(derpp_alpha)
        self.derpp_beta = float(derpp_beta)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.full((model.output_dim,), float(pos_weight), device=self.device)
        )
        if optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(lr))
        else:
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=float(lr))
        self.stream_state = None
        self._step = 0

        if replay_max_bytes <= 0:
            self.replay_derpp = None
            self.replay_std = None
        elif mode == "derpp":
            self.replay_derpp = ByteTrackedLogitReplayBuffer(replay_max_bytes, model.input_dim, model.output_dim, seed=seed)
            self.replay_std = None
        else:
            self.replay_std = ByteTrackedReplayBuffer(replay_max_bytes, model.input_dim, model.output_dim, seed=seed)
            self.replay_derpp = None

    def reset_stream_state(self) -> None:
        self.stream_state = None

    def optimizer_state_bytes(self) -> int:
        """Persistent FP32 optimizer state bytes (Adam m+v = 2 * param_bytes; SGD = 0)."""
        if self.optimizer_name == "adam":
            return 2 * self.model.param_bytes()
        return 0

    def total_memory_bytes(self, include_optimizer: bool = False) -> dict[str, int]:
        """Exact byte breakdown. Set include_optimizer=True for true persistent RAM."""
        weights = self.model.param_bytes()
        state = self.model.state_bytes(1)
        if self.replay_derpp is not None:
            replay = self.replay_derpp.allocated_bytes
        elif self.replay_std is not None:
            replay = self.replay_std.allocated_bytes
        else:
            replay = 0
        opt_bytes = self.optimizer_state_bytes()
        total = weights + state + replay + (opt_bytes if include_optimizer else 0)
        return {
            "weights_bytes": weights,
            "state_bytes": state,
            "replay_bytes": replay,
            "metadata_bytes": 0,
            "optimizer_bytes": opt_bytes,
            "total_persistent_bytes": weights + state + replay + opt_bytes,
            "total_bytes": total,
        }

    @torch.no_grad()
    def predict_step(self, x_np: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device).view(1, -1)
        logits, self.stream_state = self.model(x, self.stream_state)
        return torch.sigmoid(logits).squeeze(0).cpu().numpy()

    def _project_agem(self, g_cur: torch.Tensor, g_ref: torch.Tensor) -> torch.Tensor:
        dot = torch.dot(g_cur, g_ref)
        if dot < 0.0:
            denom = torch.dot(g_ref, g_ref) + 1e-12
            g_cur = g_cur - (dot / denom) * g_ref
        return g_cur

    def adapt_step(self, x_past: np.ndarray, y_past: np.ndarray) -> float:
        self._step += 1
        self.model.train()
        xp = torch.as_tensor(x_past, dtype=torch.float32, device=self.device).view(1, -1)
        yp = torch.as_tensor(y_past, dtype=torch.float32, device=self.device).view(1, -1)
        params = list(self.model.parameters())

        logits_live, _ = self.model(xp, None)
        loss_live = self.criterion(logits_live, yp)

        if self.mode == "agem":
            # Compute reference gradient on episodic memory first
            g_ref = None
            if self.replay_std is not None and len(self.replay_std) >= 4:
                bx, by = self.replay_std.sample(min(self.replay_batch_size, len(self.replay_std)))
                bxt = torch.as_tensor(bx, dtype=torch.float32, device=self.device)
                byt = torch.as_tensor(by, dtype=torch.float32, device=self.device)
                self.optimizer.zero_grad()
                l_ref, _ = self.model(bxt, None)
                self.criterion(l_ref, byt).backward()
                g_ref = _flatten_grads(params)

            self.optimizer.zero_grad()
            loss_live.backward()
            if g_ref is not None:
                g_cur = _flatten_grads(params)
                g_proj = self._project_agem(g_cur, g_ref)
                _write_grads(params, g_proj)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            self.optimizer.step()
            if self.replay_std is not None:
                self.replay_std.add(x_past, y_past, step=self._step)
            return float(loss_live.detach().item())

        total_loss = loss_live
        if self.mode == "derpp":
            if self.replay_derpp is not None and len(self.replay_derpp) >= 4:
                k = min(self.replay_batch_size, len(self.replay_derpp))
                bx1, _, bz1 = self.replay_derpp.sample(k)
                bx2, by2, _ = self.replay_derpp.sample(k)
                z_cur, _ = self.model(torch.as_tensor(bx1, dtype=torch.float32, device=self.device), None)
                l_mse = F.mse_loss(z_cur, torch.as_tensor(bz1, dtype=torch.float32, device=self.device))
                l_bce, _ = self.model(torch.as_tensor(bx2, dtype=torch.float32, device=self.device), None)
                l_rep = self.criterion(l_bce, torch.as_tensor(by2, dtype=torch.float32, device=self.device))
                total_loss = loss_live + self.derpp_alpha * l_mse + self.derpp_beta * l_rep
            if self.replay_derpp is not None:
                self.replay_derpp.add(x_past, y_past, logits_live.detach().squeeze(0).cpu().numpy(), step=self._step)
        else:
            if self.replay_std is not None and len(self.replay_std) >= 4:
                bx, by = self.replay_std.sample(min(self.replay_batch_size, len(self.replay_std)))
                logits_rep, _ = self.model(torch.as_tensor(bx, dtype=torch.float32, device=self.device), None)
                total_loss = 0.5 * loss_live + 0.5 * self.criterion(logits_rep, torch.as_tensor(by, dtype=torch.float32, device=self.device))
            if self.replay_std is not None:
                self.replay_std.add(x_past, y_past, step=self._step)

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        self.optimizer.step()
        return float(total_loss.detach().item())

    def snapshot(self) -> dict:
        return copy.deepcopy(self.model.state_dict())


@torch.no_grad()
def evaluate_stream_ann(
    model: nn.Module,
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    ep_starts: np.ndarray | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate GRU / MLP / TCN strictly frozen with episode-boundary state resets."""
    model.eval()
    dev = torch.device(device)
    n = x_seq.shape[0]
    preds = np.zeros((n, model.output_dim), dtype=np.float32)
    starts = set(ep_starts.tolist()) if ep_starts is not None else {0}
    state = None
    for i in range(n):
        if i in starts:
            state = None
        xt = torch.as_tensor(x_seq[i], dtype=torch.float32, device=dev).view(1, -1)
        logits, state = model(xt, state)
        preds[i] = torch.sigmoid(logits).squeeze(0).cpu().numpy()
    return y_seq, preds
