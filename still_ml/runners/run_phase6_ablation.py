#!/usr/bin/env python3
"""Phase 6: Strict total-byte-matched Level-1 ablations (5 seeds, ABCA + CBAC).

Fixes the two methodological gaps identified in Phase 5:
  1. STRICT TOTAL MEMORY BYTE MATCHING:
     In Phase 5, SNN eligibility traces (e_out + e_fc2 = 84,672 B) pushed SNN
     total memory to 483 KiB vs GRU replay's 391 KiB. Here every replay-based
     model is capped at the EXACT SAME TOTAL BYTE CEILING (390,940 B = GRU+gate),
     trimming SNN's replay buffer automatically to pay for its own traces/state.
  2. HOMEOSASIS vs. NOVELTY-GATING ISOLATION:
     Separately evaluates B7 (neither), B8a (gate only), B8b (homeostasis only),
     B8 (loss gate + homeostasis), and B8s (spike-rate gate + homeostasis).

Also reports paired Wilcoxon signed-rank p-values across 5 seeds and saves
honest plots labeled with exact seed count.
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
from scipy.stats import wilcoxon
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor, OnlineGRUAgent
from still_ml.runners.run_level1_ann import load_env_splits, train_offline_init
from still_ml.runners.run_level1_compare import (
    _agg_runs,
    run_gru_one,
    run_snn_one,
    train_offline_init_snn,
)
from still_ml.snn import STILLOnlineAgent, STILLSpikingPredictor


def compute_matched_replay_bytes(
    target_total_bytes: int,
    weights_bytes: int,
    state_bytes: int,
    metadata_bytes: int,
) -> int:
    avail = int(target_total_bytes) - int(weights_bytes) - int(state_bytes) - int(metadata_bytes)
    if avail < 4096:
        raise ValueError(
            f"Target total byte budget {target_total_bytes} leaves too little replay ({avail} B) "
            f"after weights={weights_bytes}, state={state_bytes}, meta={metadata_bytes}"
        )
    return avail


def _safe_wilcoxon(a: list[float], b: list[float]) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    try:
        res = wilcoxon(a, b)
        return {"stat": float(res.statistic), "p_value": float(res.pvalue), "mean_diff": float(np.mean(diff))}
    except ValueError:
        return {"stat": float("nan"), "p_value": float("nan"), "mean_diff": float(np.mean(diff))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-dir", default=str(REPO_ROOT / "results" / "episodes"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--init-epochs", type=int, default=14)
    parser.add_argument("--target-total-bytes", type=int, default=391_000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(1)

    ep_dir = pathlib.Path(args.ep_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    envs = ["A", "B", "C", "U"]
    splits = load_env_splits(ep_dir, envs)
    x_dim = splits["A"]["x_train"].shape[1]
    y_dim = splits["A"]["y_train"].shape[1]
    all_pos = float(np.mean([splits[e]["pos_rate_train"] for e in ["A", "B", "C"]]))
    pos_weight = float(np.clip((1.0 - all_pos) / max(all_pos, 0.05), 1.0, 10.0))

    # Compute exact replay budgets so EVERY replay-enabled model has total_bytes <= target_total_bytes
    g_probe = OnlineGRUAgent(GRURiskPredictor(x_dim, 64, 64, y_dim), mode="online_replay_gated", replay_max_bytes=16384)
    g_mem = g_probe.total_memory_bytes()
    gru_replay_budget = compute_matched_replay_bytes(
        args.target_total_bytes, g_mem["weights_bytes"], g_mem["state_bytes"], g_mem["metadata_bytes"]
    )

    s_probe = STILLOnlineAgent(
        STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate"),
        mode="still_full", replay_max_bytes=16384,
    )
    s_mem = s_probe.total_memory_bytes()
    snn_replay_budget = compute_matched_replay_bytes(
        args.target_total_bytes, s_mem["weights_bytes"], s_mem["state_bytes"], s_mem["metadata_bytes"]
    )

    print("=== Phase 6: Strict Total-Byte-Matched Level-1 Ablation ===")
    print(f"Seeds: {args.seeds} | Target total-byte ceiling: {args.target_total_bytes} B | pos_weight: {pos_weight:.2f}")
    print(f"  GRU replay budget : {gru_replay_budget} B (weights={g_mem['weights_bytes']}, state={g_mem['state_bytes']}, meta={g_mem['metadata_bytes']})")
    print(f"  SNN replay budget : {snn_replay_budget} B (weights={s_mem['weights_bytes']}, state={s_mem['state_bytes']}, traces+gate={s_mem['metadata_bytes']})")

    curricula = {
        "ABCA": ["A", "B", "C", "A"],
        "CBAC": ["C", "B", "A", "C"],
    }

    summary: dict = {
        "meta": {
            "phase": "Phase 6 strict byte-matched ablation",
            "seeds": args.seeds,
            "target_total_bytes": args.target_total_bytes,
            "gru_replay_bytes": gru_replay_budget,
            "snn_replay_bytes": snn_replay_budget,
            "pos_weight": pos_weight,
            "system_track": "System Track: not reported (software-only, no physical neuromorphic hardware measured)",
        },
        "curricula": {},
    }

    for cname, stages in curricula.items():
        print(f"\n--- Curriculum {cname}: {' -> '.join(stages)} ---", flush=True)
        f_env = stages[0]
        runs: dict[str, list[dict]] = {}

        for s in args.seeds:
            t0 = time.perf_counter()
            g0 = GRURiskPredictor(x_dim, 64, 64, y_dim)
            train_offline_init(g0, splits[f_env]["x_train"], splits[f_env]["y_train"],
                               args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            g_state = copy.deepcopy(g0.state_dict())

            s0 = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
            train_offline_init_snn(s0, splits[f_env]["x_train"], splits[f_env]["y_train"],
                                   args.init_epochs, 2e-3, 32, pos_weight, args.device, s)
            s_state = copy.deepcopy(s0.state_dict())

            # GRU matched baselines
            runs.setdefault("B4_GRU_replay", []).append(
                run_gru_one("B4_GRU_replay", "online_replay", stages, envs, splits, g_state, s, args.device, 1.5e-3, gru_replay_budget, pos_weight)
            )
            runs.setdefault("B4g_GRU_gated", []).append(
                run_gru_one("B4g_GRU_gated", "online_replay_gated", stages, envs, splits, g_state, s, args.device, 1.5e-3, gru_replay_budget, pos_weight)
            )

            # SNN strict byte-matched leave-one-out ablations (gate vs homeostasis)
            runs.setdefault("B7_SNN_rep_only", []).append(
                run_snn_one("B7_SNN_rep_only", "local_replay", stages, envs, splits, s_state, s, args.device, 4e-3, snn_replay_budget, pos_weight,
                            use_homeostasis=False)
            )
            runs.setdefault("B8a_SNN_gate_only", []).append(
                run_snn_one("B8a_SNN_gate_only", "still_full", stages, envs, splits, s_state, s, args.device, 4e-3, snn_replay_budget, pos_weight,
                            novelty_source="loss", use_homeostasis=False)
            )
            runs.setdefault("B8b_SNN_homeo_only", []).append(
                run_snn_one("B8b_SNN_homeo_only", "local_replay", stages, envs, splits, s_state, s, args.device, 4e-3, snn_replay_budget, pos_weight,
                            use_homeostasis=True)
            )
            runs.setdefault("B8_STILL_loss", []).append(
                run_snn_one("B8_STILL_loss", "still_full", stages, envs, splits, s_state, s, args.device, 4e-3, snn_replay_budget, pos_weight,
                            novelty_source="loss", use_homeostasis=True)
            )
            runs.setdefault("B8s_STILL_spk", []).append(
                run_snn_one("B8s_STILL_spk", "still_full", stages, envs, splits, s_state, s, args.device, 4e-3, snn_replay_budget, pos_weight,
                            novelty_source="spike_rate", use_homeostasis=True)
            )
            print(f"  [{cname}] seed {s} done in {time.perf_counter() - t0:.1f}s", flush=True)

        agg = {k: _agg_runs(v) for k, v in runs.items()}
        print(f"{'Model':20s} {'TotalB':>7s} {'RepB':>7s} {'AUROC-AA':>11s} {'Brier-AA↓':>10s} {'BWT(B)':>9s} {'RetB↓':>8s} {'Spars':>6s} {'p99ms':>6s}")
        for k, a in agg.items():
            print(
                f"{k:20s} {a['memory_bytes']['total_bytes']:7d} {a['memory_bytes']['replay_bytes']:7d} "
                f"{a['auroc_aa_mean']:.3f}±{a['auroc_aa_std']:.3f} "
                f"{-a['neg_brier_aa_mean']:10.4f} {a['brier_bwt_mean']:+9.4f} "
                f"{a['return_brier_mean']:8.4f} {a['sparsity']:6.3f} {a['lat_p99_ms']:6.2f}"
            )

        # Paired Wilcoxon tests vs B4_GRU_replay across seeds
        b4_au = [r["cl_auroc"]["aa"] for r in runs["B4_GRU_replay"]]
        b4_br = [-r["cl_neg_brier"]["aa"] for r in runs["B4_GRU_replay"]]
        tests = {}
        for k in ["B7_SNN_rep_only", "B8a_SNN_gate_only", "B8_STILL_loss", "B8s_STILL_spk"]:
            tests[f"{k}_vs_B4_auroc"] = _safe_wilcoxon([r["cl_auroc"]["aa"] for r in runs[k]], b4_au)
            tests[f"{k}_vs_B4_brier"] = _safe_wilcoxon([-r["cl_neg_brier"]["aa"] for r in runs[k]], b4_br)

        summary["curricula"][cname] = {"stages": stages, "models": agg, "wilcoxon_vs_B4": tests}

    out_json = out_dir / "phase6_ablation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json}")

    # Plot ablation comparison (honest seed count!)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    for ci, cname in enumerate(["ABCA", "CBAC"]):
        cdata = summary["curricula"][cname]
        labels = list(cdata["models"].keys())
        x = np.arange(len(labels))
        au_m = [cdata["models"][k]["auroc_aa_mean"] for k in labels]
        au_s = [cdata["models"][k]["auroc_aa_std"] for k in labels]
        br_m = [-cdata["models"][k]["neg_brier_aa_mean"] for k in labels]
        br_s = [cdata["models"][k]["neg_brier_aa_std"] for k in labels]
        cols = ["#1d4ed8", "#1e3a8a", "#dc2626", "#f59e0b", "#7c3aed", "#059669", "#0d9488"]

        axes[0, ci].bar(x, au_m, yerr=au_s, capsize=3, color=cols[: len(labels)])
        axes[0, ci].set_title(f"{cname} — 3-Task Mean AUROC ↑ ({len(args.seeds)} seeds, ≤391 KiB total)")
        axes[0, ci].set_ylim(0.5, 0.95)

        axes[1, ci].bar(x, br_m, yerr=br_s, capsize=3, color=cols[: len(labels)])
        axes[1, ci].set_title(f"{cname} — 3-Task Mean Brier ↓ ({len(args.seeds)} seeds, ≤391 KiB total)")

        for r in range(2):
            axes[r, ci].set_xticks(x)
            axes[r, ci].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
            axes[r, ci].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig_path = out_dir / "phase6_ablation_plot.png"
    fig.savefig(fig_path, dpi=140)
    print(f"Saved {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
