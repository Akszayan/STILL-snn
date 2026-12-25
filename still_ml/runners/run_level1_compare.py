#!/usr/bin/env python3
"""Head-to-Head Level-1 Continual-Learning Comparison: Branch A (STILL SNN) vs Branch B (GRU).

Strict fairness guarantees:
  - Identical shared Gazebo/Nav2 recorded streams (results/episodes/env_{A,B,C,U}.npz)
  - Identical chronological train/eval splits per environment
  - Parameter-matched architectures (GRU: 32,228 params vs SNN: 33,632 params, +4.4%)
  - Identical replay-buffer byte ceiling (256 KiB payload + metadata)
  - Zero task IDs and zero task-boundary resets during online adaptation
  - Clearly separated Offline Warm-Start Init vs Online Learning (no hidden backprop in STILL B6-B8)
  - Dual curricula: forward (A->B->C->A) AND reverse (C->B->A->C) across 5 seeds
  - Transparent Horowitz 45 nm MODELED energy breakdown + 'System Track: not reported'

Outputs:
  results/level1_compare_summary.json
  results/level1_compare_curves.png
  results/level1_compare_bars.png
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor, OnlineGRUAgent
from still_ml.ann.gru import evaluate_stream_gru
from still_ml.common import (
    HOROWITZ_45NM_PJ,
    compute_cl_metrics,
    compute_prediction_metrics,
    model_layer_energy,
)
from still_ml.runners.run_level1_ann import load_env_splits, train_offline_init
from still_ml.snn import STILLOnlineAgent, STILLSpikingPredictor, evaluate_stream_snn


def train_offline_init_snn(
    model: STILLSpikingPredictor,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    pos_weight: float,
    device: str,
    seed: int,
) -> None:
    """Offline surrogate-gradient BPTT warm-start ONLY (strictly separated from online plasticity)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.full((model.output_dim,), pos_weight, device=dev))
    n = x.shape[0]
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            bx = torch.as_tensor(x[idx], dtype=torch.float32, device=dev)
            by = torch.as_tensor(y[idx], dtype=torch.float32, device=dev)
            logits = model(bx)
            loss = crit(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def run_gru_one(
    label: str,
    agent_mode: str,
    stages: list[str],
    probe_envs: list[str],
    splits: dict,
    init_state: dict,
    seed: int,
    device: str,
    online_lr: float,
    replay_bytes: int,
    pos_weight: float,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_dim = splits[stages[0]]["x_train"].shape[1]
    y_dim = splits[stages[0]]["y_train"].shape[1]
    model = GRURiskPredictor(x_dim, 64, 64, y_dim)
    model.load_state_dict(copy.deepcopy(init_state))
    agent = OnlineGRUAgent(
        model, mode=agent_mode, device=device, lr=online_lr,
        replay_max_bytes=replay_bytes, pos_weight=pos_weight, seed=seed,
    )
    k = len(stages)
    auroc_mat = np.full((k, k), np.nan)
    brier_mat = np.full((k, k), np.nan)
    history, lat_ms = [], []
    for s_idx, env_key in enumerate(stages):
        xs, ys = splits[env_key]["x_train"], splits[env_key]["y_train"]
        ep_starts = set(splits[env_key]["ep_train"].tolist())
        for i in range(xs.shape[0]):
            if i in ep_starts:
                agent.reset_stream_state()
            t0 = time.perf_counter()
            agent.predict_step(xs[i])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if s_idx > 0 or agent_mode != "frozen":
                agent.adapt_step(xs[i], ys[i])
        st_ev, extra_ev = {}, {}
        for j, ev_env in enumerate(stages):
            yt, yp = evaluate_stream_gru(
                agent.model, splits[ev_env]["x_eval"], splits[ev_env]["y_eval"], splits[ev_env]["ep_eval"], device
            )
            pm = compute_prediction_metrics(yt, yp)
            auroc_mat[s_idx, j] = pm["auroc"]
            brier_mat[s_idx, j] = pm["brier"]
            st_ev[ev_env] = pm
        for ue in probe_envs:
            if ue not in st_ev:
                yt, yp = evaluate_stream_gru(
                    agent.model, splits[ue]["x_eval"], splits[ue]["y_eval"], splits[ue]["ep_eval"], device
                )
                extra_ev[ue] = compute_prediction_metrics(yt, yp)
        history.append({"stage": s_idx, "env": env_key, "stages": st_ev, "extra": extra_ev})

    cl_b = compute_cl_metrics(-brier_mat[:3, :3])
    cl_a = compute_cl_metrics(auroc_mat[:3, :3]) if not np.isnan(auroc_mat[:3, :3]).any() else {}
    return {
        "label": label,
        "family": "GRU",
        "seed": seed,
        "params": model.count_params(),
        "memory_bytes": agent.total_memory_bytes(),
        "macs_per_step": float(model.estimate_macs_per_step()),
        "active_sops": 0.0,
        "membrane_leak_ops": 0.0,
        "sparsity": 0.0,
        "lat_p50_ms": float(np.percentile(lat_ms, 50)),
        "lat_p99_ms": float(np.percentile(lat_ms, 99)),
        "cl_neg_brier": cl_b,
        "cl_auroc": cl_a,
        "return_brier": float(brier_mat[-1, 0]),
        "return_auroc": float(auroc_mat[-1, 0]),
        "unseen_U_brier": float(history[-1]["extra"].get("U", {}).get("brier", float("nan"))),
        "unseen_U_auroc": float(history[-1]["extra"].get("U", {}).get("auroc", float("nan"))),
        "history": history,
    }


def run_snn_one(
    label: str,
    agent_mode: str,
    stages: list[str],
    probe_envs: list[str],
    splits: dict,
    init_state: dict,
    seed: int,
    device: str,
    lr_local: float,
    replay_bytes: int,
    pos_weight: float,
    encoding: str = "delta_rate",
    timesteps: int = 8,
    novelty_source: str = "loss",
    use_homeostasis: bool = True,
    plastic_hidden: bool = True,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_dim = splits[stages[0]]["x_train"].shape[1]
    y_dim = splits[stages[0]]["y_train"].shape[1]
    model = STILLSpikingPredictor(
        input_dim=x_dim, h1_dim=160, h2_dim=108, output_dim=y_dim,
        timesteps=timesteps, encoding=encoding,
    )
    model.load_state_dict(copy.deepcopy(init_state))
    agent = STILLOnlineAgent(
        model, mode=agent_mode, device=device, lr_local=lr_local,
        replay_max_bytes=replay_bytes, pos_weight=pos_weight,
        novelty_source=novelty_source, use_homeostasis=use_homeostasis,
        plastic_hidden=plastic_hidden, seed=seed,
    )
    k = len(stages)
    auroc_mat = np.full((k, k), np.nan)
    brier_mat = np.full((k, k), np.nan)
    history, lat_ms, sops, leaks, spars = [], [], [], [], []
    for s_idx, env_key in enumerate(stages):
        xs, ys = splits[env_key]["x_train"], splits[env_key]["y_train"]
        ep_starts = set(splits[env_key]["ep_train"].tolist())
        for i in range(xs.shape[0]):
            if i in ep_starts:
                agent.reset_stream_state()
            t0 = time.perf_counter()
            agent.predict_step(xs[i])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            sops.append(agent.last_sops)
            leaks.append(agent.last_leak_ops)
            spars.append(agent.last_sparsity)
            if s_idx > 0 or agent_mode != "frozen":
                agent.adapt_step(xs[i], ys[i])
        st_ev, extra_ev = {}, {}
        for j, ev_env in enumerate(stages):
            yt, yp, _ = evaluate_stream_snn(agent.model, splits[ev_env]["x_eval"], splits[ev_env]["y_eval"], device)
            pm = compute_prediction_metrics(yt, yp)
            auroc_mat[s_idx, j] = pm["auroc"]
            brier_mat[s_idx, j] = pm["brier"]
            st_ev[ev_env] = pm
        for ue in probe_envs:
            if ue not in st_ev:
                yt, yp, _ = evaluate_stream_snn(agent.model, splits[ue]["x_eval"], splits[ue]["y_eval"], device)
                extra_ev[ue] = compute_prediction_metrics(yt, yp)
        history.append({"stage": s_idx, "env": env_key, "stages": st_ev, "extra": extra_ev})

    cl_b = compute_cl_metrics(-brier_mat[:3, :3])
    cl_a = compute_cl_metrics(auroc_mat[:3, :3]) if not np.isnan(auroc_mat[:3, :3]).any() else {}
    return {
        "label": label,
        "family": "SNN",
        "seed": seed,
        "params": model.count_params(),
        "memory_bytes": agent.total_memory_bytes(),
        "macs_per_step": 0.0,
        "active_sops": float(np.mean(sops)),
        "membrane_leak_ops": float(np.mean(leaks)),
        "sparsity": float(np.mean(spars)),
        "lat_p50_ms": float(np.percentile(lat_ms, 50)),
        "lat_p99_ms": float(np.percentile(lat_ms, 99)),
        "cl_neg_brier": cl_b,
        "cl_auroc": cl_a,
        "return_brier": float(brier_mat[-1, 0]),
        "return_auroc": float(auroc_mat[-1, 0]),
        "unseen_U_brier": float(history[-1]["extra"].get("U", {}).get("brier", float("nan"))),
        "unseen_U_auroc": float(history[-1]["extra"].get("U", {}).get("auroc", float("nan"))),
        "history": history,
    }


def _agg_runs(rlist: list[dict]) -> dict:
    return {
        "family": rlist[0]["family"],
        "params": rlist[0]["params"],
        "memory_bytes": rlist[0]["memory_bytes"],
        "macs_per_step": rlist[0]["macs_per_step"],
        "active_sops": float(np.mean([r["active_sops"] for r in rlist])),
        "membrane_leak_ops": float(np.mean([r["membrane_leak_ops"] for r in rlist])),
        "sparsity": float(np.mean([r["sparsity"] for r in rlist])),
        "lat_p50_ms": float(np.mean([r["lat_p50_ms"] for r in rlist])),
        "lat_p99_ms": float(np.mean([r["lat_p99_ms"] for r in rlist])),
        "neg_brier_aa_mean": float(np.mean([r["cl_neg_brier"]["aa"] for r in rlist])),
        "neg_brier_aa_std": float(np.std([r["cl_neg_brier"]["aa"] for r in rlist])),
        "brier_af_mean": float(np.mean([r["cl_neg_brier"]["af"] for r in rlist])),
        "brier_bwt_mean": float(np.mean([r["cl_neg_brier"]["bwt"] for r in rlist])),
        "auroc_aa_mean": float(np.nanmean([r["cl_auroc"].get("aa", np.nan) for r in rlist])),
        "auroc_aa_std": float(np.nanstd([r["cl_auroc"].get("aa", np.nan) for r in rlist])),
        "auroc_bwt_mean": float(np.nanmean([r["cl_auroc"].get("bwt", np.nan) for r in rlist])),
        "return_brier_mean": float(np.mean([r["return_brier"] for r in rlist])),
        "return_brier_std": float(np.std([r["return_brier"] for r in rlist])),
        "unseen_U_brier_mean": float(np.nanmean([r["unseen_U_brier"] for r in rlist])),
        "unseen_U_auroc_mean": float(np.nanmean([r["unseen_U_auroc"] for r in rlist])),
        "history_mean_first_env_brier": np.mean(
            [[h["stages"][list(h["stages"].keys())[0]]["brier"] for h in r["history"]] for r in rlist],
            axis=0,
        ).tolist(),
        "history_std_first_env_brier": np.std(
            [[h["stages"][list(h["stages"].keys())[0]]["brier"] for h in r["history"]] for r in rlist],
            axis=0,
        ).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-dir", default=str(REPO_ROOT / "results" / "episodes"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--init-epochs", type=int, default=16)
    parser.add_argument("--replay-bytes", type=int, default=262_144)
    parser.add_argument("--device", default="cpu")  # CPU is faster for batch-1 streaming 32k-param nets!
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)

    ep_dir = pathlib.Path(args.ep_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    envs = ["A", "B", "C", "U"]
    splits = load_env_splits(ep_dir, envs)
    if splits["U"]["x_eval"].shape[0] < 20:
        print("NOTE: Env U has very few samples; unseen metrics may be NaN.")

    all_pos = float(np.mean([splits[e]["pos_rate_train"] for e in ["A", "B", "C"]]))
    pos_weight = float(np.clip((1.0 - all_pos) / max(all_pos, 0.05), 1.0, 10.0))

    print("=== STILL Level-1 Head-to-Head Comparison (STILL SNN vs GRU ANN) ===")
    print(f"Device: {args.device} | Seeds: {args.seeds} | Replay ceiling: {args.replay_bytes} B | pos_weight: {pos_weight:.2f}")
    for e, d in splits.items():
        print(f"  Env {e}: train={d['x_train'].shape[0]} (pos={d['pos_rate_train']:.3f}) | eval={d['x_eval'].shape[0]} (pos={d['pos_rate_eval']:.3f})")

    curricula = {
        "ABCA": ["A", "B", "C", "A"],
        "CBAC": ["C", "B", "A", "C"],
    }

    gru_specs = [
        ("B2_GRU_frozen", "frozen"),
        ("B3_GRU_online_ft", "online_ft"),
        ("B4_GRU_replay", "online_replay"),
        ("B4g_GRU_replay_gated", "online_replay_gated"),
        ("B4e_GRU_ewc", "online_ewc"),
    ]
    snn_specs = [
        ("B5_SNN_frozen", "frozen", {}),
        ("B6_SNN_local_no_rep", "local_no_replay", {}),
        ("B7_SNN_local_replay", "local_replay", {}),
        ("B8_STILL_loss_gate", "still_full", {"novelty_source": "loss", "use_homeostasis": True}),
        ("B8s_STILL_spk_gate", "still_full", {"novelty_source": "spike_rate", "use_homeostasis": True}),
    ]

    summary: dict = {
        "meta": {
            "seeds": args.seeds,
            "replay_max_bytes": args.replay_bytes,
            "init_epochs": args.init_epochs,
            "pos_weight": pos_weight,
            "device": args.device,
            "snn_init_disclosure": "Offline surrogate-gradient BPTT warm-start on Stage 0; online B6-B8 strictly gradient-free 3-factor local plasticity.",
            "system_track": "System Track: not reported (software-only, no physical neuromorphic hardware measured)",
        },
        "curricula": {},
    }

    for cname, stages in curricula.items():
        print(f"\n--- Curriculum {cname}: {' -> '.join(stages)} ---")
        f_env = stages[0]
        x_dim = splits[f_env]["x_train"].shape[1]
        y_dim = splits[f_env]["y_train"].shape[1]

        runs_by_label: dict[str, list[dict]] = {}
        for s in args.seeds:
            t_s = time.perf_counter()
            g0 = GRURiskPredictor(x_dim, 64, 64, y_dim)
            train_offline_init(g0, splits[f_env]["x_train"], splits[f_env]["y_train"],
                               args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            g_state = copy.deepcopy(g0.state_dict())

            s0 = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
            train_offline_init_snn(s0, splits[f_env]["x_train"], splits[f_env]["y_train"],
                                   args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            s_state = copy.deepcopy(s0.state_dict())

            for lbl, amode in gru_specs:
                runs_by_label.setdefault(lbl, []).append(
                    run_gru_one(lbl, amode, stages, envs, splits, g_state, s, args.device, 1.5e-3, args.replay_bytes, pos_weight)
                )
            for lbl, amode, kw in snn_specs:
                runs_by_label.setdefault(lbl, []).append(
                    run_snn_one(lbl, amode, stages, envs, splits, s_state, s, args.device, 4e-3, args.replay_bytes, pos_weight, **kw)
                )
            print(f"  [{cname}] seed {s} done in {time.perf_counter() - t_s:.1f}s", flush=True)

        # Joint upper bounds (GRU & SNN)
        jx = np.concatenate([splits[e]["x_train"] for e in ["A", "B", "C"]], axis=0)
        jy = np.concatenate([splits[e]["y_train"] for e in ["A", "B", "C"]], axis=0)
        j_gru_b, j_snn_b = [], []
        for s in args.seeds:
            jg = GRURiskPredictor(x_dim, 64, 64, y_dim)
            train_offline_init(jg, jx, jy, args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            yt, yp = evaluate_stream_gru(jg, splits[f_env]["x_eval"], splits[f_env]["y_eval"], splits[f_env]["ep_eval"], args.device)
            j_gru_b.append(compute_prediction_metrics(yt, yp)["brier"])

            js = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
            train_offline_init_snn(js, jx, jy, args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            yt, yp, _ = evaluate_stream_snn(js, splits[f_env]["x_eval"], splits[f_env]["y_eval"], args.device)
            j_snn_b.append(compute_prediction_metrics(yt, yp)["brier"])

        agg = {lbl: _agg_runs(rlist) for lbl, rlist in runs_by_label.items()}
        print(f"{'Model':22s} {'Params':>7s} {'TotalB':>7s} {'AUROC-AA':>11s} {'Brier-AA↓':>10s} {'BWT(Brier)':>10s} {'RetBrier↓':>10s} {'Sparsity':>8s} {'p99(ms)':>7s}")
        for lbl, a in agg.items():
            print(
                f"{lbl:22s} {a['params']:7d} {a['memory_bytes']['total_bytes']:7d} "
                f"{a['auroc_aa_mean']:.3f}±{a['auroc_aa_std']:.3f} "
                f"{-a['neg_brier_aa_mean']:10.4f} {a['brier_bwt_mean']:+10.4f} "
                f"{a['return_brier_mean']:10.4f} {a['sparsity']:8.3f} {a['lat_p99_ms']:7.2f}"
            )
        print(f"  Joint UB ({f_env} Brier): GRU={np.mean(j_gru_b):.4f} | SNN={np.mean(j_snn_b):.4f}")

        # Transparent Horowitz 45 nm modeled energy (inference only, single sample)
        g_macs = int(agg["B2_GRU_frozen"]["macs_per_step"])
        g_params = int(agg["B2_GRU_frozen"]["params"])
        s_sops = int(round(agg["B8_STILL_loss_gate"]["active_sops"]))
        s_params = int(agg["B8_STILL_loss_gate"]["params"])
        s_spars = float(agg["B8_STILL_loss_gate"]["sparsity"])

        e_gru_fp32 = model_layer_energy("GRU FP32 (1MB SRAM)", g_params, 4, g_macs, HOROWITZ_45NM_PJ["fp32_mac"], (g_params * 4) // 8, HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, (g_params * 4) / 1e6)
        e_gru_int8 = model_layer_energy("GRU INT8 (1MB SRAM)", g_params, 1, g_macs, HOROWITZ_45NM_PJ["int8_mac"], g_params // 8, HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, g_params / 1e6)
        e_snn_unpk = model_layer_energy("SNN T=8 unpacked (1MB SRAM)", s_params, 1, s_sops, HOROWITZ_45NM_PJ["int32_add"], s_sops, HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, s_params / 1e6)
        e_snn_pack = model_layer_energy("SNN T=8 packed (1MB SRAM)", s_params, 1, s_sops, HOROWITZ_45NM_PJ["int32_add"], s_sops // 8, HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, s_params / 1e6)

        summary["curricula"][cname] = {
            "stages": stages,
            "joint_ub_first_env_brier": {"GRU": float(np.mean(j_gru_b)), "SNN": float(np.mean(j_snn_b))},
            "models": agg,
            "modeled_energy_45nm_ratios": {
                "note": "MODELED (Algorithm Track — Horowitz ISSCC 2014, 45 nm, 0.9 V ratios, NOT measured hardware power). Excludes leak/router/trace-RW.",
                "snn_activation_sparsity": s_spars,
                "gru_fp32_dynamic_uj": e_gru_fp32.dynamic_total_uj,
                "gru_int8_dynamic_uj": e_gru_int8.dynamic_total_uj,
                "snn_unpacked_dynamic_uj": e_snn_unpk.dynamic_total_uj,
                "snn_packed_dynamic_uj": e_snn_pack.dynamic_total_uj,
                "sram_leakage_1ms_uj": e_gru_int8.leakage_uj,
            },
        }

    out_json = out_dir / "level1_compare_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json}")

    # Plot 1: Retention curves (Brier on first env across stages)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), squeeze=False)
    plot_keys = [
        ("B2_GRU_frozen", "--", "tab:gray"),
        ("B3_GRU_online_ft", "-o", "tab:blue"),
        ("B4_GRU_replay", "-o", "tab:cyan"),
        ("B4g_GRU_replay_gated", "-s", "navy"),
        ("B5_SNN_frozen", ":", "tab:pink"),
        ("B6_SNN_local_no_rep", "-^", "tab:orange"),
        ("B7_SNN_local_replay", "-^", "tab:red"),
        ("B8_STILL_loss_gate", "-D", "crimson"),
        ("B8s_STILL_spk_gate", "-P", "tab:green"),
    ]
    for ci, (cname, cdata) in enumerate(summary["curricula"].items()):
        ax = axes[0, ci]
        stages = cdata["stages"]
        xs = np.arange(len(stages))
        for k, fmt, col in plot_keys:
            if k in cdata["models"]:
                mu = np.array(cdata["models"][k]["history_mean_first_env_brier"])
                ax.plot(xs, mu, fmt, color=col, linewidth=1.8, markersize=5, label=k)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"After {i}:{e}" for i, e in enumerate(stages)])
        ax.set_ylabel(f"Held-out Brier on Env {stages[0]} (↓ better)")
        ax.set_title(f"Retention Curves — {cname} ({len(args.seeds)} seeds)")
        ax.grid(True, alpha=0.3)
        if ci == 1:
            ax.legend(fontsize=7.5, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    p1 = out_dir / "level1_compare_curves.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    print(f"Saved {p1}")

    # Plot 2: AUROC-AA & Return Brier comparison bars (ABCA vs CBAC)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = list(summary["curricula"]["ABCA"]["models"].keys())
    x = np.arange(len(labels))
    w = 0.36
    for i, (cname, col) in enumerate([("ABCA", "#2b6cb0"), ("CBAC", "#d97706")]):
        au = [summary["curricula"][cname]["models"][k]["auroc_aa_mean"] for k in labels]
        rb = [summary["curricula"][cname]["models"][k]["return_brier_mean"] for k in labels]
        axes[0].bar(x + (i - 0.5) * w, au, w, label=cname, color=col)
        axes[1].bar(x + (i - 0.5) * w, rb, w, label=cname, color=col)
    axes[0].set_title("3-Task Mean AUROC (↑ better)")
    axes[1].set_title("Return-Stage Brier on Initial Env (↓ better)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    p2 = out_dir / "level1_compare_bars.png"
    fig.savefig(p2, dpi=140, bbox_inches="tight")
    print(f"Saved {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
