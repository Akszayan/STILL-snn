#!/usr/bin/env python3
"""Level-1 Continual-Learning Benchmark for Branch B (GRU baselines).

Runs strictly on the shared recorded streams results/episodes/env_{A,B,C,U}.npz
with ZERO task IDs and ZERO task-boundary resets during online adaptation.

Baselines evaluated:
  B2        : Frozen GRU (offline init on Stage 0 only)
  B3        : Online fine-tuned GRU (no replay)
  B4        : Online GRU + byte-tracked reservoir replay (256 KiB)
  B4_gated  : Online GRU + byte-tracked replay + DualTimescaleNoveltyGate
  B4_ewc    : Online GRU + Online diagonal EWC (Fisher bytes tracked)
  Joint     : Upper-bound interleaved reference trained on all train splits

Outputs:
  results/level1_ann_summary.json
  results/level1_ann_curves.png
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


def load_env_splits(ep_dir: pathlib.Path, envs: list[str], val_frac: float = 0.25) -> dict[str, dict]:
    """Load each env .npz and split chronologically into train (online) and held-out eval."""
    data = {}
    for e in envs:
        p = ep_dir / f"env_{e}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing episode file: {p}")
        z = np.load(p)
        x = z["x"].astype(np.float32)
        y = z["y"].astype(np.float32)
        ep_starts = z["ep_starts"].astype(np.int64) if "ep_starts" in z else np.array([0], dtype=np.int64)
        n = x.shape[0]
        split = max(1, int(round(n * (1.0 - val_frac))))
        tr_starts = ep_starts[ep_starts < split]
        ev_starts = ep_starts[ep_starts >= split] - split
        if ev_starts.size == 0 or ev_starts[0] != 0:
            ev_starts = np.insert(ev_starts[ev_starts > 0], 0, 0)
        data[e] = {
            "x_train": x[:split], "y_train": y[:split], "ep_train": tr_starts,
            "x_eval": x[split:], "y_eval": y[split:], "ep_eval": ev_starts,
            "pos_rate_train": float(y[:split].mean()),
            "pos_rate_eval": float(y[split:].mean()),
            "contacts": int(z["contacts"].sum()) if "contacts" in z else 0,
        }
    return data


def train_offline_init(
    model: GRURiskPredictor,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    pos_weight: float,
    device: str,
    seed: int,
) -> None:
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
            logits, _ = model(bx, None)
            loss = crit(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def run_curriculum_for_mode(
    mode_name: str,
    agent_mode: str,
    stages: list[str],
    probe_envs: list[str],
    splits: dict[str, dict],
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
    model = GRURiskPredictor(input_dim=x_dim, embed_dim=64, hidden_dim=64, output_dim=y_dim)
    model.load_state_dict(copy.deepcopy(init_state))

    agent = OnlineGRUAgent(
        model=model,
        mode=agent_mode,
        device=device,
        lr=online_lr,
        replay_max_bytes=replay_bytes,
        pos_weight=pos_weight,
        seed=seed,
    )

    k = len(stages)
    auroc_mat = np.full((k, k), np.nan, dtype=np.float64)
    brier_mat = np.full((k, k), np.nan, dtype=np.float64)
    probe_history: list[dict] = []
    latencies_ms: list[float] = []

    for s_idx, env_key in enumerate(stages):
        xs = splits[env_key]["x_train"]
        ys = splits[env_key]["y_train"]
        ep_starts = set(splits[env_key]["ep_train"].tolist())
        # NOTE: No task ID and no optimizer/replay/gate reset between stages!
        for i in range(xs.shape[0]):
            if i in ep_starts:
                agent.reset_stream_state()
            t0 = time.perf_counter()
            agent.predict_step(xs[i])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            # First stage already used for offline init in B2; still expose B3+ uniformly
            if s_idx > 0 or agent_mode != "frozen":
                agent.adapt_step(xs[i], ys[i])

        # Frozen probe evaluation on all stages & probe_envs
        stage_eval = {}
        for j, eval_env in enumerate(stages):
            yt, yp = evaluate_stream_gru(
                agent.model, splits[eval_env]["x_eval"], splits[eval_env]["y_eval"],
                splits[eval_env]["ep_eval"], device=device,
            )
            pm = compute_prediction_metrics(yt, yp)
            auroc_mat[s_idx, j] = pm["auroc"]
            brier_mat[s_idx, j] = pm["brier"]
            stage_eval[eval_env] = pm

        unseen_eval = {}
        for ue in probe_envs:
            if ue not in stage_eval:
                yt, yp = evaluate_stream_gru(
                    agent.model, splits[ue]["x_eval"], splits[ue]["y_eval"],
                    splits[ue]["ep_eval"], device=device,
                )
                unseen_eval[ue] = compute_prediction_metrics(yt, yp)
        probe_history.append({"after_stage": s_idx, "env": env_key, "stages": stage_eval, "extra": unseen_eval})

    # For standard 3-task CL metrics use unique first 3 stages (e.g. A, B, C)
    cl_brier = compute_cl_metrics(-brier_mat[:3, :3])  # negative Brier so higher = better
    cl_auroc = compute_cl_metrics(auroc_mat[:3, :3]) if not np.isnan(auroc_mat[:3, :3]).any() else {}
    return {
        "mode": mode_name,
        "seed": seed,
        "params": agent.model.count_params(),
        "macs_per_step": agent.model.estimate_macs_per_step(),
        "memory_bytes": agent.total_memory_bytes(),
        "latency_ms": {
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "p99": float(np.percentile(latencies_ms, 99)),
        },
        "auroc_matrix": auroc_mat.tolist(),
        "brier_matrix": brier_mat.tolist(),
        "cl_neg_brier_3task": cl_brier,
        "cl_auroc_3task": cl_auroc,
        "return_stage_brier": float(brier_mat[-1, 0]),
        "return_stage_auroc": float(auroc_mat[-1, 0]),
        "final_unseen_U": probe_history[-1]["extra"].get("U", {}),
        "probe_history": probe_history,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-dir", default=str(REPO_ROOT / "results" / "episodes"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--curriculum", choices=["ABCA", "CBAC", "BOTH"], default="BOTH")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--init-epochs", type=int, default=18)
    parser.add_argument("--online-lr", type=float, default=2e-3)
    parser.add_argument("--replay-bytes", type=int, default=262_144)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ep_dir = pathlib.Path(args.ep_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    envs = ["A", "B", "C", "U"]
    splits = load_env_splits(ep_dir, envs)
    print("Loaded splits:")
    for e, d in splits.items():
        print(
            f"  Env {e}: train={d['x_train'].shape[0]} (pos={d['pos_rate_train']:.3f}) | "
            f"eval={d['x_eval'].shape[0]} (pos={d['pos_rate_eval']:.3f}) | contacts={d['contacts']}"
        )

    curricula = {}
    if args.curriculum in ("ABCA", "BOTH"):
        curricula["ABCA"] = ["A", "B", "C", "A"]
    if args.curriculum in ("CBAC", "BOTH"):
        curricula["CBAC"] = ["C", "B", "A", "C"]

    modes = [
        ("B2_frozen", "frozen"),
        ("B3_online_ft", "online_ft"),
        ("B4_replay", "online_replay"),
        ("B4_gated", "online_replay_gated"),
        ("B4_ewc", "online_ewc"),
    ]

    all_pos = np.mean([splits[e]["pos_rate_train"] for e in ["A", "B", "C"]])
    pos_weight = float(np.clip((1.0 - all_pos) / max(all_pos, 0.05), 1.0, 10.0))
    print(f"Using balanced BCE pos_weight={pos_weight:.2f} | device={args.device}")

    summary: dict = {
        "meta": {
            "branch": "B_GRU",
            "seeds": args.seeds,
            "replay_max_bytes": args.replay_bytes,
            "init_epochs": args.init_epochs,
            "online_lr": args.online_lr,
            "pos_weight": pos_weight,
            "system_track": "System Track: not reported (software-only, no physical neuromorphic hardware measured)",
        },
        "splits": {e: {k: v for k, v in d.items() if not isinstance(v, np.ndarray)} for e, d in splits.items()},
        "curricula": {},
    }

    for cname, stages in curricula.items():
        print(f"\n=== Curriculum {cname}: {' -> '.join(stages)} ===")
        first_env = stages[0]
        x_dim = splits[first_env]["x_train"].shape[1]
        y_dim = splits[first_env]["y_train"].shape[1]

        # Compute Joint Upper Bound across seeds
        joint_x = np.concatenate([splits[e]["x_train"] for e in ["A", "B", "C"]], axis=0)
        joint_y = np.concatenate([splits[e]["y_train"] for e in ["A", "B", "C"]], axis=0)
        joint_evals = []
        for s in args.seeds:
            jm = GRURiskPredictor(x_dim, 64, 64, y_dim)
            train_offline_init(jm, joint_x, joint_y, args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            ev = {}
            for e in ["A", "B", "C", "U"]:
                yt, yp = evaluate_stream_gru(jm, splits[e]["x_eval"], splits[e]["y_eval"], splits[e]["ep_eval"], args.device)
                ev[e] = compute_prediction_metrics(yt, yp)
            joint_evals.append(ev)

        mode_results: dict[str, list[dict]] = {mname: [] for mname, _ in modes}
        for s in args.seeds:
            base = GRURiskPredictor(x_dim, 64, 64, y_dim)
            train_offline_init(
                base, splits[first_env]["x_train"], splits[first_env]["y_train"],
                args.init_epochs, 2e-3, 32, pos_weight, args.device, s,
            )
            init_state = copy.deepcopy(base.state_dict())
            for mname, amode in modes:
                res = run_curriculum_for_mode(
                    mname, amode, stages, envs, splits, init_state, s, args.device,
                    args.online_lr, args.replay_bytes, pos_weight,
                )
                mode_results[mname].append(res)

        agg = {}
        for mname, rlist in mode_results.items():
            aa_vals = [r["cl_neg_brier_3task"]["aa"] for r in rlist]
            bwt_vals = [r["cl_neg_brier_3task"]["bwt"] for r in rlist]
            af_vals = [r["cl_neg_brier_3task"]["af"] for r in rlist]
            ret_b = [r["return_stage_brier"] for r in rlist]
            au_vals = [r["cl_auroc_3task"].get("aa", float("nan")) for r in rlist]
            u_b = [r["final_unseen_U"].get("brier", float("nan")) for r in rlist]
            p50 = [r["latency_ms"]["p50"] for r in rlist]
            p99 = [r["latency_ms"]["p99"] for r in rlist]
            agg[mname] = {
                "params": rlist[0]["params"],
                "macs_per_step": rlist[0]["macs_per_step"],
                "memory_bytes": rlist[0]["memory_bytes"],
                "neg_brier_aa_mean": float(np.mean(aa_vals)),
                "neg_brier_aa_std": float(np.std(aa_vals)),
                "brier_af_mean": float(np.mean(af_vals)),
                "brier_bwt_mean": float(np.mean(bwt_vals)),
                "auroc_aa_mean": float(np.nanmean(au_vals)),
                "auroc_aa_std": float(np.nanstd(au_vals)),
                "return_brier_mean": float(np.mean(ret_b)),
                "return_brier_std": float(np.std(ret_b)),
                "unseen_U_brier_mean": float(np.nanmean(u_b)),
                "latency_p50_ms": float(np.mean(p50)),
                "latency_p99_ms": float(np.mean(p99)),
                "raw_runs": rlist,
            }
            print(
                f"  {mname:10s} | negBrier-AA={agg[mname]['neg_brier_aa_mean']:.4f}±{agg[mname]['neg_brier_aa_std']:.4f} "
                f"| AUROC-AA={agg[mname]['auroc_aa_mean']:.3f} | BWT={agg[mname]['brier_bwt_mean']:+.4f} "
                f"| retBrier={agg[mname]['return_brier_mean']:.4f} | U-Brier={agg[mname]['unseen_U_brier_mean']:.4f} "
                f"| totalB={agg[mname]['memory_bytes']['total_bytes']} | p99={agg[mname]['latency_p99_ms']:.2f}ms"
            )

        # Horowitz 45 nm modeled energy reference (single-pass inference, FP32 vs INT8)
        macs = agg["B2_frozen"]["macs_per_step"]
        params = agg["B2_frozen"]["params"]
        e_fp32 = model_layer_energy(
            "GRU FP32 1MB SRAM (Modeled)", params, 4, macs, HOROWITZ_45NM_PJ["fp32_mac"],
            (params * 4) // 8, HOROWITZ_45NM_PJ["sram_1mb_64b"], inference_window_ms=1.0,
            sram_mb_active=(params * 4) / 1e6,
        )
        e_int8 = model_layer_energy(
            "GRU INT8 1MB SRAM (Modeled)", params, 1, macs, HOROWITZ_45NM_PJ["int8_mac"],
            params // 8, HOROWITZ_45NM_PJ["sram_1mb_64b"], inference_window_ms=1.0,
            sram_mb_active=params / 1e6,
        )

        summary["curricula"][cname] = {
            "stages": stages,
            "joint_upper_bound": {
                e: {
                    "brier_mean": float(np.mean([je[e]["brier"] for je in joint_evals])),
                    "auroc_mean": float(np.nanmean([je[e]["auroc"] for je in joint_evals])),
                }
                for e in ["A", "B", "C", "U"]
            },
            "modes": agg,
            "modeled_energy_45nm": {
                "fp32_dynamic_uj": e_fp32.dynamic_total_uj,
                "int8_dynamic_uj": e_int8.dynamic_total_uj,
                "note": e_int8.mode,
            },
        }
        print(
            f"  Joint UB   | A-Brier={summary['curricula'][cname]['joint_upper_bound']['A']['brier_mean']:.4f} "
            f"| B-Brier={summary['curricula'][cname]['joint_upper_bound']['B']['brier_mean']:.4f} "
            f"| C-Brier={summary['curricula'][cname]['joint_upper_bound']['C']['brier_mean']:.4f} "
            f"| U-Brier={summary['curricula'][cname]['joint_upper_bound']['U']['brier_mean']:.4f}"
        )

    out_json = out_dir / "level1_ann_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json}")

    # Plot summary figure
    n_c = len(curricula)
    fig, axes = plt.subplots(1, n_c, figsize=(6.5 * n_c, 4.4), squeeze=False)
    for ci, (cname, cdata) in enumerate(summary["curricula"].items()):
        ax = axes[0, ci]
        stages = cdata["stages"]
        first_env = stages[0]
        xs = np.arange(len(stages))
        for mname, mdata in cdata["modes"].items():
            # Mean Brier on first_env across seeds at each stage (lower is better!)
            b_curve = np.array([
                [ph["stages"][first_env]["brier"] for ph in r["probe_history"]]
                for r in mdata["raw_runs"]
            ])
            mu = b_curve.mean(axis=0)
            sd = b_curve.std(axis=0)
            ax.plot(xs, mu, marker="o", linewidth=2, label=mname)
            ax.fill_between(xs, mu - sd, mu + sd, alpha=0.14)
        ax.axhline(
            cdata["joint_upper_bound"][first_env]["brier_mean"],
            linestyle="--", color="black", linewidth=1.2, label="Joint UB",
        )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"After {i}:{e}" for i, e in enumerate(stages)])
        ax.set_ylabel(f"Held-out Brier on Env {first_env} (↓ better)")
        ax.set_title(f"Branch B (GRU) Retention — {cname}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = out_dir / "level1_ann_curves.png"
    fig.savefig(fig_path, dpi=140)
    print(f"Saved {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
