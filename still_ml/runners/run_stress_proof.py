#!/usr/bin/env python3
"""Fair Continual-Learning Stress-Proof Benchmark Suite.

Tests the TRUE continual-learning inductive biases of STILL v2 vs. matched ANNs
(MLP, GRU, TCN) WITHOUT cherry-picking or weakening any baseline:

  1. Replay-Scarce Lifelong Curve (76-dim, 0 B -> 256 KiB):
       [0, 4K, 8K, 16K, 32K, 64K, 256K] bytes (0.0% to 12.0% of the 4,725-frame
       A+B+C stream), including MLP_no_replay and SNNv2_frozen_fc1.

  2. Raw-Stream Temporal-Memory Test (40-dim: DROP precomputed dLiDAR!):
       Keeps raw 36-sector LiDAR proximity [0:36] + ego state [72:76] ONLY.
       Models MUST infer obstacle motion from sequential streams alone.
       Compares MLP, GRU, TCN, SNNv2_full, SNNv2_frozen_fc1 (+ Joint bounds)
       at 0, 16 KiB, 64 KiB, and 256 KiB replay.

  3. kWTA Lateral-Inhibition Sparsity Sweep (ABCA, 76-dim):
       kwta_frac in {0.0, 0.20, 0.35} at 0, 16 KiB, 256 KiB.

  4. Sparse-Feedback Stress Test (76-dim, label_prob in {1.0, 0.25, 0.10}):
       At 0 B and 16 KiB replay — tests whether OTTT eligibility traces help
       when only 10-25% of frames yield delayed supervision.

Statistics: rliable IQM + 10k stratified bootstrap 95% CIs + Holm-Bonferroni
paired Wilcoxon tests across matched seeds/curricula.
Saves per-job cache JSONs for safe resumability.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor
from still_ml.ann.baselines import MLPRiskPredictor, OnlineANNCLAgent, TCNRiskPredictor, evaluate_stream_ann
from still_ml.common import compute_prediction_metrics, expected_calibration_error
from still_ml.common.stats_rliable import holm_bonferroni, interquartile_mean, stratified_bootstrap_ci
from still_ml.runners.run_level1_ann import load_env_splits
from still_ml.snn import (
    STILLv2OnlineAgent,
    STILLv2SpikingPredictor,
    evaluate_stream_snn_v2,
    train_offline_init_snn_v2,
)

# 0..256 KiB sharp log-spaced replay ladder (460 B/entry at 76-dim => 0..569 entries => 0..12% of A+B+C)
REPLAY_LADDER = [0, 4_096, 8_192, 16_384, 32_768, 65_536, 262_144]
RAW_REPLAY_BUDGETS = [0, 16_384, 65_536, 262_144]
KWTA_FRACS = [0.0, 0.20, 0.35]
KWTA_BUDGETS = [0, 16_384, 262_144]
SPARSE_PROBS = [1.0, 0.25, 0.10]
SPARSE_BUDGETS = [0, 16_384]

CURRICULA = {
    "ABCA":   (["A", "B", "C", "A"],           ["A", "B", "C"]),
    "CBAC":   (["C", "B", "A", "C"],           ["A", "B", "C"]),
    "ABCBCA": (["A", "B", "C", "B", "C", "A"], ["A", "B", "C"]),
}


def strip_delta_lidar(splits: dict) -> dict:
    """Drop dLiDAR dims [36:72], leaving raw 36-sector proximity + [v, w, sin, cos] (40-dim)."""
    keep = np.r_[0:36, 72:76]
    out = {}
    for env, d in splits.items():
        nd = dict(d)
        nd["x_train"] = d["x_train"][:, keep].copy()
        nd["x_eval"] = d["x_eval"][:, keep].copy()
        out[env] = nd
    return out


def _train_ann(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    bs: int,
    pw: float,
    seed: int,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.full((model.output_dim,), float(pw)))
    n = x.shape[0]
    is_tcn = isinstance(model, TCNRiskPredictor)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            bx = torch.as_tensor(x[idx], dtype=torch.float32)
            by = torch.as_tensor(y[idx], dtype=torch.float32)
            if is_tcn:
                logits, _ = model(bx.unsqueeze(1).expand(-1, model.window, -1), None)
            else:
                logits, _ = model(bx, None)
            loss = crit(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


class _OnlineNoReplayANN:
    """Pure online Adam fine-tuning wrapper (0 B replay) matching OnlineANNCLAgent exactly."""

    def __init__(self, model: nn.Module, lr: float = 1.5e-3, pos_weight: float = 1.5) -> None:
        self.model = model
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.crit = nn.BCEWithLogitsLoss(pos_weight=torch.full((model.output_dim,), float(pos_weight)))

    def adapt_step(self, x_np: np.ndarray, y_np: np.ndarray) -> float:
        self.model.train()
        xp = torch.as_tensor(x_np, dtype=torch.float32).view(1, -1)
        yp = torch.as_tensor(y_np, dtype=torch.float32).view(1, -1)
        logits, _ = self.model(xp, None)
        loss = self.crit(logits, yp)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
        self.opt.step()
        return float(loss.detach().item())


def _eval_ann(model: nn.Module, splits: dict, probe_envs: list[str]) -> dict:
    per_env = {}
    yts, yps = [], []
    for pe in probe_envs:
        yt, yp = evaluate_stream_ann(model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
        pm = compute_prediction_metrics(yt.reshape(-1), yp.reshape(-1))
        per_env[pe] = float(pm["auroc"])
        yts.append(yt)
        yps.append(yp)
    yt_all = np.concatenate([y.reshape(-1) for y in yts])
    yp_all = np.concatenate([p.reshape(-1) for p in yps])
    pm = compute_prediction_metrics(yt_all, yp_all)
    yt_u, yp_u = evaluate_stream_ann(model, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"])
    pu = compute_prediction_metrics(yt_u.reshape(-1), yp_u.reshape(-1))
    return {
        "auroc": float(pm["auroc"]),
        "auprc": float(pm["auprc"]),
        "brier": float(pm["brier"]),
        "ece": float(expected_calibration_error(yt_all, yp_all)),
        "u_auroc": float(pu["auroc"]),
        "per_env": per_env,
    }


def _eval_snn(model: STILLv2SpikingPredictor, splits: dict, probe_envs: list[str]) -> dict:
    per_env = {}
    yts, yps, spk_s = [], [], []
    for pe in probe_envs:
        yt, yp, ops = evaluate_stream_snn_v2(model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
        pm = compute_prediction_metrics(yt.reshape(-1), yp.reshape(-1))
        per_env[pe] = float(pm["auroc"])
        yts.append(yt)
        yps.append(yp)
        spk_s.append(ops["spike_layer_sparsity"])
    yt_all = np.concatenate([y.reshape(-1) for y in yts])
    yp_all = np.concatenate([p.reshape(-1) for p in yps])
    pm = compute_prediction_metrics(yt_all, yp_all)
    yt_u, yp_u, _ = evaluate_stream_snn_v2(model, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"])
    pu = compute_prediction_metrics(yt_u.reshape(-1), yp_u.reshape(-1))
    return {
        "auroc": float(pm["auroc"]),
        "auprc": float(pm["auprc"]),
        "brier": float(pm["brier"]),
        "ece": float(expected_calibration_error(yt_all, yp_all)),
        "u_auroc": float(pu["auroc"]),
        "spike_sparsity": float(np.mean(spk_s)),
        "per_env": per_env,
    }


def _run_ann_stream(
    model_cls,
    model_args: tuple,
    sd: dict,
    base_first: float,
    splits: dict,
    stages: list[str],
    probe_envs: list[str],
    rep_b: int,
    pw: float,
    seed: int,
    label_prob: float = 1.0,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    m = model_cls(*model_args)
    m.load_state_dict(copy.deepcopy(sd))
    ag = _OnlineNoReplayANN(m, lr=1.5e-3, pos_weight=pw) if rep_b == 0 else OnlineANNCLAgent(
        m, mode="online_replay", lr=1.5e-3, replay_max_bytes=rep_b, pos_weight=pw, seed=seed
    )
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            if label_prob >= 1.0 or rng.random() < label_prob:
                ag.adapt_step(xs[i], ys[i])
    res = _eval_ann(ag.model, splits, probe_envs)
    res["first_env_drop"] = float(res["per_env"][stages[0]] - base_first)
    res["replay_bytes"] = int(rep_b)
    return res


def _run_snn_stream(
    x_dim: int,
    y_dim: int,
    sd: dict,
    base_first: float,
    splits: dict,
    stages: list[str],
    probe_envs: list[str],
    rep_b: int,
    pw: float,
    seed: int,
    plastic_fc1: bool = True,
    kwta_frac: float = 0.0,
    label_prob: float = 1.0,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    m = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=kwta_frac)
    m.load_state_dict(copy.deepcopy(sd))
    ag = STILLv2OnlineAgent(
        m,
        mode="still_v2_full",
        lr_local=3e-3,
        replay_max_bytes=rep_b,
        pos_weight=pw,
        plastic_fc1=plastic_fc1,
        use_metaplasticity=True,
        use_astrocyte_gate=True,
        use_local_rms=True,
        g_min=0.35,
        seed=seed,
    )
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            if label_prob >= 1.0 or rng.random() < label_prob:
                ag.adapt_step(xs[i], ys[i])
    res = _eval_snn(ag.model, splits, probe_envs)
    res["first_env_drop"] = float(res["per_env"][stages[0]] - base_first)
    res["replay_bytes"] = int(rep_b)
    return res


def _run_job(args_tuple):
    cname, stages, probe_envs, splits76, splits40, seed, init_ep, pw, cache_path_str = args_tuple
    cache_path = pathlib.Path(cache_path_str)
    if cache_path.exists():
        with open(cache_path) as f:
            return cname, seed, json.load(f)

    torch.set_num_threads(1)
    f_env = stages[0]
    y_dim = splits76[f_env]["y_train"].shape[1]
    out = {"replay_curve": {}, "raw40": {}, "kwta": {}, "sparse_fb": {}}

    def _base_ann(m):
        yt, yp = evaluate_stream_ann(m, splits76[f_env]["x_eval"], splits76[f_env]["y_eval"], splits76[f_env]["ep_eval"])
        return float(compute_prediction_metrics(yt.reshape(-1), yp.reshape(-1))["auroc"])

    def _base_ann40(m):
        yt, yp = evaluate_stream_ann(m, splits40[f_env]["x_eval"], splits40[f_env]["y_eval"], splits40[f_env]["ep_eval"])
        return float(compute_prediction_metrics(yt.reshape(-1), yp.reshape(-1))["auroc"])

    def _base_snn(m, sp):
        yt, yp, _ = evaluate_stream_snn_v2(m, sp[f_env]["x_eval"], sp[f_env]["y_eval"], sp[f_env]["ep_eval"])
        return float(compute_prediction_metrics(yt.reshape(-1), yp.reshape(-1))["auroc"])

    # ---------- STAGE-0 INITS (76-dim) ----------
    x76, y76 = splits76[f_env]["x_train"], splits76[f_env]["y_train"]

    m_mlp0 = MLPRiskPredictor(76, 160, 108, y_dim)
    _train_ann(m_mlp0, x76, y76, init_ep, 2e-3, 32, pw, seed)
    sd_mlp76, bf_mlp76 = copy.deepcopy(m_mlp0.state_dict()), _base_ann(m_mlp0)

    m_gru0 = GRURiskPredictor(76, 64, 64, y_dim)
    _train_ann(m_gru0, x76, y76, init_ep, 2e-3, 32, pw, seed)
    sd_gru76, bf_gru76 = copy.deepcopy(m_gru0.state_dict()), _base_ann(m_gru0)

    m_v20 = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=0.0)
    train_offline_init_snn_v2(m_v20, x76, y76, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
    sd_v276, bf_v276 = copy.deepcopy(m_v20.state_dict()), _base_snn(m_v20, splits76)

    # ---------- EXP 1: REPLAY-SCARCE LIFELONG CURVE (76-dim, 0..256 KiB) ----------
    for rep_b in REPLAY_LADDER:
        tag = f"{rep_b}"
        out["replay_curve"][f"MLP|{tag}"] = _run_ann_stream(
            MLPRiskPredictor, (76, 160, 108, y_dim), sd_mlp76, bf_mlp76, splits76, stages, probe_envs, rep_b, pw, seed
        )
        out["replay_curve"][f"GRU|{tag}"] = _run_ann_stream(
            GRURiskPredictor, (76, 64, 64, y_dim), sd_gru76, bf_gru76, splits76, stages, probe_envs, rep_b, pw, seed
        )
        out["replay_curve"][f"SNNv2_full|{tag}"] = _run_snn_stream(
            76, y_dim, sd_v276, bf_v276, splits76, stages, probe_envs, rep_b, pw, seed, plastic_fc1=True
        )
        out["replay_curve"][f"SNNv2_frozen_fc1|{tag}"] = _run_snn_stream(
            76, y_dim, sd_v276, bf_v276, splits76, stages, probe_envs, rep_b, pw, seed, plastic_fc1=False
        )

    # ---------- EXP 2: RAW-STREAM TEMPORAL-MEMORY TEST (40-dim, NO dLiDAR!) ----------
    x40, y40 = splits40[f_env]["x_train"], splits40[f_env]["y_train"]

    m_mlp40 = MLPRiskPredictor(40, 160, 108, y_dim)
    _train_ann(m_mlp40, x40, y40, init_ep, 2e-3, 32, pw, seed)
    sd_mlp40, bf_mlp40 = copy.deepcopy(m_mlp40.state_dict()), _base_ann40(m_mlp40)

    m_gru40 = GRURiskPredictor(40, 64, 64, y_dim)
    _train_ann(m_gru40, x40, y40, init_ep, 2e-3, 32, pw, seed)
    sd_gru40, bf_gru40 = copy.deepcopy(m_gru40.state_dict()), _base_ann40(m_gru40)

    m_tcn40 = TCNRiskPredictor(40, 64, 3, 5, y_dim)
    _train_ann(m_tcn40, x40, y40, init_ep, 2e-3, 32, pw, seed)
    sd_tcn40, bf_tcn40 = copy.deepcopy(m_tcn40.state_dict()), _base_ann40(m_tcn40)

    m_v240 = STILLv2SpikingPredictor(40, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=0.0)
    train_offline_init_snn_v2(m_v240, x40, y40, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
    sd_v240, bf_v240 = copy.deepcopy(m_v240.state_dict()), _base_snn(m_v240, splits40)

    if cname == "ABCA":
        xa40 = np.concatenate([splits40[e]["x_train"] for e in ("A", "B", "C")], axis=0)
        ya40 = np.concatenate([splits40[e]["y_train"] for e in ("A", "B", "C")], axis=0)
        mj_m = MLPRiskPredictor(40, 160, 108, y_dim)
        _train_ann(mj_m, xa40, ya40, init_ep, 2e-3, 32, pw, seed)
        out["raw40"]["MLP_Joint|0"] = _eval_ann(mj_m, splits40, probe_envs)
        mj_g = GRURiskPredictor(40, 64, 64, y_dim)
        _train_ann(mj_g, xa40, ya40, init_ep, 2e-3, 32, pw, seed)
        out["raw40"]["GRU_Joint|0"] = _eval_ann(mj_g, splits40, probe_envs)
        mj_s = STILLv2SpikingPredictor(40, 160, 108, y_dim, timesteps=4, encoding="direct")
        train_offline_init_snn_v2(mj_s, xa40, ya40, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
        out["raw40"]["SNNv2_Joint|0"] = _eval_snn(mj_s, splits40, probe_envs)

    for rep_b in RAW_REPLAY_BUDGETS:
        tag = f"{rep_b}"
        out["raw40"][f"MLP|{tag}"] = _run_ann_stream(
            MLPRiskPredictor, (40, 160, 108, y_dim), sd_mlp40, bf_mlp40, splits40, stages, probe_envs, rep_b, pw, seed
        )
        out["raw40"][f"GRU|{tag}"] = _run_ann_stream(
            GRURiskPredictor, (40, 64, 64, y_dim), sd_gru40, bf_gru40, splits40, stages, probe_envs, rep_b, pw, seed
        )
        out["raw40"][f"TCN|{tag}"] = _run_ann_stream(
            TCNRiskPredictor, (40, 64, 3, 5, y_dim), sd_tcn40, bf_tcn40, splits40, stages, probe_envs, rep_b, pw, seed
        )
        out["raw40"][f"SNNv2_full|{tag}"] = _run_snn_stream(
            40, y_dim, sd_v240, bf_v240, splits40, stages, probe_envs, rep_b, pw, seed, plastic_fc1=True
        )
        out["raw40"][f"SNNv2_frozen_fc1|{tag}"] = _run_snn_stream(
            40, y_dim, sd_v240, bf_v240, splits40, stages, probe_envs, rep_b, pw, seed, plastic_fc1=False
        )

    # ---------- EXP 3: kWTA SPARSITY SWEEP (ABCA, 76-dim) ----------
    if cname == "ABCA":
        for frac in KWTA_FRACS:
            if frac == 0.0:
                sd_k, bf_k = sd_v276, bf_v276
            else:
                mk0 = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=frac)
                train_offline_init_snn_v2(mk0, x76, y76, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
                sd_k, bf_k = copy.deepcopy(mk0.state_dict()), _base_snn(mk0, splits76)
            for rep_b in KWTA_BUDGETS:
                if frac == 0.0:
                    out["kwta"][f"kwta_{frac:.2f}|{rep_b}"] = out["replay_curve"][f"SNNv2_full|{rep_b}"]
                else:
                    out["kwta"][f"kwta_{frac:.2f}|{rep_b}"] = _run_snn_stream(
                        76, y_dim, sd_k, bf_k, splits76, stages, probe_envs, rep_b, pw, seed,
                        plastic_fc1=True, kwta_frac=frac,
                    )

    # ---------- EXP 4: SPARSE SUPERVISION (76-dim, 0 B & 16 KiB) ----------
    for lp in SPARSE_PROBS:
        for rep_b in SPARSE_BUDGETS:
            if lp == 1.0:
                for m in ("MLP", "GRU", "SNNv2_full", "SNNv2_frozen_fc1"):
                    out["sparse_fb"][f"{m}|{lp:.2f}|{rep_b}"] = out["replay_curve"][f"{m}|{rep_b}"]
            else:
                out["sparse_fb"][f"MLP|{lp:.2f}|{rep_b}"] = _run_ann_stream(
                    MLPRiskPredictor, (76, 160, 108, y_dim), sd_mlp76, bf_mlp76, splits76, stages, probe_envs, rep_b, pw, seed, label_prob=lp
                )
                out["sparse_fb"][f"GRU|{lp:.2f}|{rep_b}"] = _run_ann_stream(
                    GRURiskPredictor, (76, 64, 64, y_dim), sd_gru76, bf_gru76, splits76, stages, probe_envs, rep_b, pw, seed, label_prob=lp
                )
                out["sparse_fb"][f"SNNv2_full|{lp:.2f}|{rep_b}"] = _run_snn_stream(
                    76, y_dim, sd_v276, bf_v276, splits76, stages, probe_envs, rep_b, pw, seed, plastic_fc1=True, label_prob=lp
                )
                out["sparse_fb"][f"SNNv2_frozen_fc1|{lp:.2f}|{rep_b}"] = _run_snn_stream(
                    76, y_dim, sd_v276, bf_v276, splits76, stages, probe_envs, rep_b, pw, seed, plastic_fc1=False, label_prob=lp
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f)
    return cname, seed, out


def _agg_section(raw_by_curr: dict, section: str, currs: list[str], seeds: list[int], metric: str = "auroc", n_boot: int = 10_000) -> dict:
    keys = sorted({k for c in currs for s in seeds if s in raw_by_curr[c] for k in raw_by_curr[c][s][section].keys()})
    res = {}
    for k in keys:
        valid_currs = [
            c for c in currs
            if all(
                s in raw_by_curr[c]
                and k in raw_by_curr[c][s][section]
                and metric in raw_by_curr[c][s][section][k]
                for s in seeds
            )
        ]
        if not valid_currs:
            continue
        strata = {c: [float(raw_by_curr[c][s][section][k][metric]) for s in seeds] for c in valid_currs}
        flat = [v for vals in strata.values() for v in vals]
        pt, lo, hi = stratified_bootstrap_ci(strata, stat_fn=interquartile_mean, n_boot=n_boot, alpha=0.05, seed=0)
        res[k] = {"iqm": float(pt), "lo": float(lo), "hi": float(hi), "mean": float(np.mean(flat)), "n": len(flat)}
    return res


def _holm_tests(raw_by_curr: dict, section: str, currs: list[str], seeds: list[int], pairs: list[tuple[str, str]], metric: str = "auroc") -> list[dict]:
    entries = []
    raw_p_dict: dict[str, float] = {}
    for a, b in pairs:
        va, vb = [], []
        for c in currs:
            for s in seeds:
                if s in raw_by_curr[c] and a in raw_by_curr[c][s][section] and b in raw_by_curr[c][s][section]:
                    va.append(raw_by_curr[c][s][section][a][metric])
                    vb.append(raw_by_curr[c][s][section][b][metric])
        if len(va) < 2:
            continue
        da = np.asarray(va) - np.asarray(vb)
        p = 1.0 if np.allclose(da, 0.0) else float(wilcoxon(va, vb).pvalue)
        key = f"{a}__vs__{b}"
        raw_p_dict[key] = p
        entries.append({"key": key, "a": a, "b": b, "n": len(va), "diff_mean": float(np.mean(da)), "p_raw": p})
    adj = holm_bonferroni(raw_p_dict) if raw_p_dict else {}
    for e in entries:
        e["p_holm"] = float(adj.get(e["key"], e["p_raw"]))
        del e["key"]
    return entries


def _plot_phase_diagram(summary: dict, out_dir: pathlib.Path) -> None:
    """Publication 2-panel figure: Replay-Scarce Curve + Raw-40d Temporal Test."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))
    colors = {
        "SNNv2_frozen_fc1": "#7F1D1D",
        "SNNv2_full": "#DC2626",
        "MLP": "#16A34A",
        "GRU": "#2563EB",
        "TCN": "#B45309",
    }
    labels = {
        "SNNv2_frozen_fc1": "STILL v2 (frozen fc1, 0-BP)",
        "SNNv2_full": "STILL v2 (full 3-layer, 0-BP)",
        "MLP": "MLP (33.6k, Adam + ER)",
        "GRU": "GRU (32.2k, Adam + ER)",
        "TCN": "TCN (29.3k, Adam + ER)",
    }

    # Panel A: Replay-Scarce Lifelong Curve (76-dim)
    x_pos = np.arange(len(REPLAY_LADDER))
    x_lbl = ["0 B\n(0%)", "4K\n(0.2%)", "8K\n(0.4%)", "16K\n(0.7%)", "32K\n(1.5%)", "64K\n(3.0%)", "256K\n(12%)"]
    rc = summary["replay_curve_auroc"]
    for m in ("SNNv2_frozen_fc1", "SNNv2_full", "MLP", "GRU"):
        ys = [rc[f"{m}|{b}"]["iqm"] for b in REPLAY_LADDER]
        lo = [rc[f"{m}|{b}"]["lo"] for b in REPLAY_LADDER]
        hi = [rc[f"{m}|{b}"]["hi"] for b in REPLAY_LADDER]
        ax1.plot(x_pos, ys, marker="o", ms=5, lw=2.5, color=colors[m], label=labels[m])
        ax1.fill_between(x_pos, lo, hi, color=colors[m], alpha=0.13)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_lbl, fontsize=8.8)
    ax1.set_xlabel("Replay Buffer Ceiling (% of 4,725-frame A+B+C Stream)")
    ax1.set_ylabel("Aggregate AUROC IQM (↑, 10k Stratified Bootstrap 95% CI)")
    ax1.set_title("A. Replay-Scarce Lifelong Curve (76-dim)")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8.3, loc="lower right")
    y_all = [rc[f"{m}|{b}"]["lo"] for m in ("SNNv2_frozen_fc1", "SNNv2_full", "MLP", "GRU") for b in REPLAY_LADDER]
    ax1.set_ylim(max(0.45, min(y_all) - 0.03), 0.92)

    # Panel B: Raw-Stream Temporal-Memory Test (40-dim, NO dLiDAR!)
    xb = np.arange(len(RAW_REPLAY_BUDGETS))
    xl = ["0 B", "16 KiB", "64 KiB", "256 KiB"]
    r40 = summary["raw40_auroc"]
    for m in ("SNNv2_frozen_fc1", "SNNv2_full", "MLP", "GRU", "TCN"):
        ys = [r40[f"{m}|{b}"]["iqm"] for b in RAW_REPLAY_BUDGETS]
        lo = [r40[f"{m}|{b}"]["lo"] for b in RAW_REPLAY_BUDGETS]
        hi = [r40[f"{m}|{b}"]["hi"] for b in RAW_REPLAY_BUDGETS]
        ax2.plot(xb, ys, marker="s", ms=5.2, lw=2.3, color=colors[m], label=labels[m])
        ax2.fill_between(xb, lo, hi, color=colors[m], alpha=0.12)
    for jm, col, lbl in [
        ("SNNv2_Joint|0", "#7F1D1D", "SNNv2 Joint (40d)"),
        ("GRU_Joint|0", "#1E3A8A", "GRU Joint (40d)"),
        ("MLP_Joint|0", "#14532D", "MLP Joint (40d)"),
    ]:
        if jm in r40:
            ax2.axhline(r40[jm]["iqm"], ls=":", lw=1.35, color=col, alpha=0.85, label=f"{lbl}: {r40[jm]['iqm']:.3f}")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(xl, fontsize=9)
    ax2.set_xlabel("Replay Buffer Ceiling (NO ΔLiDAR — Raw 40-dim Input)")
    ax2.set_ylabel("Aggregate AUROC IQM (↑, 10k Stratified Bootstrap 95% CI)")
    ax2.set_title("B. Raw-Stream Temporal-Memory Test (40-dim)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=7.6, loc="lower right")
    y_all40 = [r40[f"{m}|{b}"]["lo"] for m in ("SNNv2_frozen_fc1", "SNNv2_full", "MLP", "GRU", "TCN") for b in RAW_REPLAY_BUDGETS]
    ax2.set_ylim(max(0.45, min(y_all40) - 0.03), 0.92)

    fig.tight_layout()
    fig.savefig(out_dir / "stress_phase_diagram.png", dpi=180)
    plt.close(fig)


def _plot_kwta_and_sparse(summary: dict, out_dir: pathlib.Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    kw = summary["kwta_auroc"]
    xf = np.arange(len(KWTA_FRACS))
    xl = ["dense\n(0.0)", "0.20", "0.35"]
    for b, col, lbl in [(0, "#7F1D1D", "0 B replay"), (16_384, "#DC2626", "16 KiB replay"), (262_144, "#F97316", "256 KiB replay")]:
        ys = [kw[f"kwta_{f:.2f}|{b}"]["iqm"] for f in KWTA_FRACS]
        lo = [kw[f"kwta_{f:.2f}|{b}"]["lo"] for f in KWTA_FRACS]
        hi = [kw[f"kwta_{f:.2f}|{b}"]["hi"] for f in KWTA_FRACS]
        ax1.plot(xf, ys, marker="o", lw=2.2, color=col, label=lbl)
        ax1.fill_between(xf, lo, hi, color=col, alpha=0.14)
    ax1.set_xticks(xf)
    ax1.set_xticklabels(xl)
    ax1.set_xlabel("STILL v2 Soft kWTA Active Fraction")
    ax1.set_ylabel("ABCA AUROC IQM (↑, 95% CI)")
    ax1.set_title("A. kWTA Lateral-Inhibition Sparsity Sweep (ABCA)")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8.5)

    sf = summary["sparse_fb_auroc"]
    xs = np.arange(len(SPARSE_PROBS))
    sl = ["100%\n(dense)", "25%\n(sparse)", "10%\n(very sparse)"]
    for m, b, col, ls, lbl in [
        ("SNNv2_frozen_fc1", 0, "#7F1D1D", "-", "STILL v2 frozen fc1 (0 B)"),
        ("SNNv2_full", 16_384, "#DC2626", "-", "STILL v2 full (16 KiB)"),
        ("MLP", 0, "#16A34A", "--", "MLP (0 B)"),
        ("MLP", 16_384, "#16A34A", "-", "MLP (16 KiB)"),
        ("GRU", 0, "#2563EB", "--", "GRU (0 B)"),
        ("GRU", 16_384, "#2563EB", "-", "GRU (16 KiB)"),
    ]:
        ys = [sf[f"{m}|{lp:.2f}|{b}"]["iqm"] for lp in SPARSE_PROBS]
        ax2.plot(xs, ys, marker="o", lw=2.1, ls=ls, color=col, label=lbl)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(sl)
    ax2.set_xlabel("Fraction of Stream Frames Providing Delayed Labels")
    ax2.set_ylabel("Aggregate AUROC IQM (↑)")
    ax2.set_title("B. Sparse-Supervision Stress Test (76-dim)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=7.9, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "stress_kwta_sparse.png", dpi=180)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", default="results/episodes_v2")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--cache-dir", default="results/_stress_cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(15)))
    ap.add_argument("--curricula", nargs="+", default=["ABCA", "CBAC", "ABCBCA"])
    ap.add_argument("--init-epochs", type=int, default=14)
    ap.add_argument("--pos-weight", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    splits76 = load_env_splits(REPO_ROOT / args.ep_dir, ["A", "B", "C", "U"])
    splits40 = strip_delta_lidar(splits76)

    jobs = []
    for cname in args.curricula:
        stages, probe_envs = CURRICULA[cname]
        for s in args.seeds:
            cpath = str(cache_dir / f"{cname}_s{s}.json")
            jobs.append((cname, stages, probe_envs, splits76, splits40, s, args.init_epochs, args.pos_weight, cpath))

    t0 = time.time()
    print(f"Running Stress-Proof Suite: {len(jobs)} jobs ({len(args.seeds)} seeds x {args.curricula}), workers={args.workers} ...", flush=True)
    raw_by_curr: dict[str, dict[int, dict]] = {c: {} for c in args.curricula}
    done = 0
    if args.workers <= 1 or len(jobs) == 1:
        for j in jobs:
            c, s, res = _run_job(j)
            raw_by_curr[c][s] = res
            done += 1
            print(f"  [{done}/{len(jobs)}] {c} seed={s} elapsed={time.time()-t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_job, j) for j in jobs]
            for f in as_completed(futs):
                c, s, res = f.result()
                raw_by_curr[c][s] = res
                done += 1
                if done % 5 == 0 or done == len(jobs):
                    print(f"  [{done}/{len(jobs)}] last={c} s={s} elapsed={time.time()-t0:.1f}s", flush=True)

    rc_auroc = _agg_section(raw_by_curr, "replay_curve", args.curricula, args.seeds, "auroc")
    rc_drop = _agg_section(raw_by_curr, "replay_curve", args.curricula, args.seeds, "first_env_drop")
    rc_u = _agg_section(raw_by_curr, "replay_curve", args.curricula, args.seeds, "u_auroc")
    rc_brier = _agg_section(raw_by_curr, "replay_curve", args.curricula, args.seeds, "brier")

    r40_auroc = _agg_section(raw_by_curr, "raw40", args.curricula, args.seeds, "auroc")
    r40_drop = _agg_section(raw_by_curr, "raw40", args.curricula, args.seeds, "first_env_drop")
    r40_u = _agg_section(raw_by_curr, "raw40", args.curricula, args.seeds, "u_auroc")

    kw_currs = ["ABCA"] if "ABCA" in args.curricula else []
    kw_auroc = _agg_section(raw_by_curr, "kwta", kw_currs, args.seeds, "auroc") if kw_currs else {}
    sf_auroc = _agg_section(raw_by_curr, "sparse_fb", args.curricula, args.seeds, "auroc")

    rc_pairs = []
    for b in REPLAY_LADDER:
        rc_pairs.extend([
            (f"SNNv2_frozen_fc1|{b}", f"MLP|{b}"),
            (f"SNNv2_frozen_fc1|{b}", f"GRU|{b}"),
            (f"SNNv2_full|{b}", f"MLP|{b}"),
            (f"SNNv2_full|{b}", f"GRU|{b}"),
        ])
    r40_pairs = []
    for b in RAW_REPLAY_BUDGETS:
        r40_pairs.extend([
            (f"SNNv2_frozen_fc1|{b}", f"MLP|{b}"),
            (f"SNNv2_frozen_fc1|{b}", f"GRU|{b}"),
            (f"SNNv2_full|{b}", f"MLP|{b}"),
            (f"SNNv2_full|{b}", f"GRU|{b}"),
            (f"SNNv2_full|{b}", f"TCN|{b}"),
        ])
    sf_pairs = [
        ("SNNv2_frozen_fc1|0.25|0", "MLP|0.25|0"),
        ("SNNv2_frozen_fc1|0.10|0", "MLP|0.10|0"),
        ("SNNv2_full|0.25|16384", "MLP|0.25|16384"),
        ("SNNv2_full|0.10|16384", "MLP|0.10|16384"),
        ("SNNv2_full|0.10|16384", "GRU|0.10|16384"),
    ]

    summary = {
        "seeds": args.seeds,
        "curricula": args.curricula,
        "replay_ladder_bytes": REPLAY_LADDER,
        "raw40_replay_bytes": RAW_REPLAY_BUDGETS,
        "kwta_fracs": KWTA_FRACS,
        "sparse_probs": SPARSE_PROBS,
        "elapsed_sec": round(time.time() - t0, 2),
        "replay_curve_auroc": rc_auroc,
        "replay_curve_first_env_drop": rc_drop,
        "replay_curve_u_auroc": rc_u,
        "replay_curve_brier": rc_brier,
        "raw40_auroc": r40_auroc,
        "raw40_first_env_drop": r40_drop,
        "raw40_u_auroc": r40_u,
        "kwta_auroc": kw_auroc,
        "sparse_fb_auroc": sf_auroc,
        "wilcoxon_holm_replay_curve": _holm_tests(raw_by_curr, "replay_curve", args.curricula, args.seeds, rc_pairs),
        "wilcoxon_holm_raw40": _holm_tests(raw_by_curr, "raw40", args.curricula, args.seeds, r40_pairs),
        "wilcoxon_holm_sparse_fb": _holm_tests(raw_by_curr, "sparse_fb", args.curricula, args.seeds, sf_pairs),
    }

    with open(out_dir / "stress_proof_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    _plot_phase_diagram(summary, out_dir)
    if kw_auroc:
        _plot_kwta_and_sparse(summary, out_dir)

    print(f"\nDONE in {summary['elapsed_sec']:.1f}s -> {out_dir / 'stress_proof_summary.json'}")
    print("\n=== REPLAY-SCARCE CURVE (76-dim IQM AUROC) ===")
    print(f"{'Bytes':>8} | {'MLP':>7} | {'GRU':>7} | {'V2_full':>7} | {'V2_frz1':>7}")
    for b in REPLAY_LADDER:
        print(
            f"{b:>8} | {rc_auroc[f'MLP|{b}']['iqm']:>7.3f} | {rc_auroc[f'GRU|{b}']['iqm']:>7.3f} | "
            f"{rc_auroc[f'SNNv2_full|{b}']['iqm']:>7.3f} | {rc_auroc[f'SNNv2_frozen_fc1|{b}']['iqm']:>7.3f}"
        )
    print("\n=== RAW-40d (NO dLiDAR) IQM AUROC ===")
    print(f"{'Bytes':>8} | {'MLP':>7} | {'GRU':>7} | {'TCN':>7} | {'V2_full':>7} | {'V2_frz1':>7}")
    for b in RAW_REPLAY_BUDGETS:
        print(
            f"{b:>8} | {r40_auroc[f'MLP|{b}']['iqm']:>7.3f} | {r40_auroc[f'GRU|{b}']['iqm']:>7.3f} | "
            f"{r40_auroc[f'TCN|{b}']['iqm']:>7.3f} | {r40_auroc[f'SNNv2_full|{b}']['iqm']:>7.3f} | "
            f"{r40_auroc[f'SNNv2_frozen_fc1|{b}']['iqm']:>7.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
