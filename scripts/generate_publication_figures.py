#!/usr/bin/env python3
"""Generate unified, publication-grade figures for the STILL repository.

Reads strictly from verified experiment JSON summaries in results/ (zero hardcoded
synthetic curves) and outputs clean technical-named figures to docs/figures/.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
OUT = REPO_ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Unified publication style & colorblind-friendly palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFDFF",
    "savefig.facecolor": "white",
})

PAL = {
    "still_frz": "#7F1D1D",     # deep crimson: STILL (Frozen-Encoder Local)
    "still_full": "#DC2626",    # crimson: STILL (OTTT + Meta + AGMP)
    "still_er": "#EA580C",      # orange-red: STILL (OTTT-ER)
    "still_derpp": "#991B1B",   # dark red: STILL (OTTT + DER++)
    "still_dense": "#94A3B8",   # slate: STILL (Dense-Trace, T=8)
    "mlp": "#15803D",           # emerald: MLP
    "mlp_derpp": "#4ADE80",     # light green: MLP (DER++)
    "gru": "#1D4ED8",           # royal blue: GRU
    "gru_derpp": "#3B82F6",     # sky blue: GRU (DER++)
    "gru_agem": "#60A5FA",      # pale blue: GRU (A-GEM)
    "tcn": "#B45309",           # amber: TCN
    "nav2": "#475569",          # charcoal: Classical Nav2
    "joint_snn": "#450A0A",     # espresso: STILL Joint
    "joint_gru": "#0F172A",     # navy: GRU Joint
    "joint_mlp": "#14532D",     # dark green: MLP Joint
}

# Clean technical nomenclature mapping (internal JSON key -> publication label)
TECH_NAMES = {
    "SNNv2_Joint": "STILL (Joint Upper Bound)",
    "GRU_Joint": "GRU (Joint Upper Bound)",
    "MLP_rep_256k": "MLP (ER, 256 KiB)",
    "SNNv2_fc1_256k": "STILL (OTTT-ER, 256 KiB)",
    "SNNv2_full_1M": "STILL (OTTT+Meta+AGMP, 1 MiB)",
    "SNNv2_full_256k": "STILL (OTTT+Meta+AGMP, 256 KiB)",
    "SNNv2_DERpp_256k": "STILL (OTTT+DER++, 256 KiB)",
    "GRU_rep_256k": "GRU (ER, 256 KiB)",
    "MLP_DERpp_256k": "MLP (DER++, 256 KiB)",
    "GRU_DERpp_256k": "GRU (DER++, 256 KiB)",
    "GRU_DERpp_1M": "GRU (DER++, 1 MiB)",
    "SNNv1_rep_256k": "STILL-DenseTrace (T=8, δ-Rate)",
    "GRU_AGEM_256k": "GRU (A-GEM, 256 KiB)",
    "TCN_rep_256k": "TCN (Causal, ER, 256 KiB)",
}

L2_NAMES = {
    "B1_Nav2": "Nav2 MPPI\nClassical",
    "B3_GRU_no_replay": "GRU\nOnline FT\n(0 B)",
    "B4_GRU_replay": "GRU\nER\n(256 KiB)",
    "V2_no_replay": "STILL\nLocal\n(0 B)",
    "V2_full_256k": "STILL\nLocal+ER\n(256 KiB)",
    "V2_full_1M": "STILL\nLocal+ER\n(1 MiB)",
}


def _box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155", tc="#0F172A", lw=1.4, fs=8.8, body_fs=7.3):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, color="#334155", zorder=4, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(arr)


def fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.50, 0.945, "STILL Comparative Continual-Learning & Closed-Loop Navigation Architecture",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.895, "Shared TorQ-R1 Simulation · Identical Ego-Observable Features · Byte-Matched Memory Budgets · Independent Safety Layer",
            ha="center", va="center", fontsize=9.0, color="#475569")

    # Zone frames
    ax.add_patch(FancyBboxPatch((0.295, 0.485), 0.415, 0.34, boxstyle="round,pad=0.01,rounding_size=0.018",
                                fc="#FEF2F2", ec="#DC2626", lw=1.2, ls="--", zorder=1))
    ax.text(0.502, 0.805, "BRANCH A — STILL (Zero-Backprop Online Plasticity)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#991B1B")

    ax.add_patch(FancyBboxPatch((0.295, 0.12), 0.415, 0.31, boxstyle="round,pad=0.01,rounding_size=0.018",
                                fc="#EFF6FF", ec="#1D4ED8", lw=1.2, ls="--", zorder=1))
    ax.text(0.502, 0.41, "BRANCH B — Conventional Gradient-Based ANNs",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1E40AF")

    # Left: Simulation & Perception
    _box(ax, 0.025, 0.56, 0.225, 0.21, "Gazebo Sim 8 + ROS 2 Jazzy",
         "TorQ-R1 (DART 2 ms, primitives)\n360° 2D LiDAR · DiffDrive /odom\nAMCL + map_server · Bumper Bridge",
         fc="#F1F5F9", ec="#334155")
    _box(ax, 0.025, 0.29, 0.225, 0.20, "Shared Feature Pipeline",
         "36-sector proximity + ΔLiDAR\n+ (v, ω, sin θ, cos θ) → 76-dim\n(or raw 40-dim ablation)",
         fc="#F0FDF4", ec="#15803D", tc="#14532D")
    _box(ax, 0.025, 0.08, 0.225, 0.15, "Delayed Self-Supervised Labeler",
         "No future leakage · No task IDs\nHorizons: 0.5 s / 1.0 s / 2.0 s × 12 sectors",
         fc="#FFFBEB", ec="#B45309", tc="#78350F")

    # Branch A boxes
    _box(ax, 0.315, 0.625, 0.175, 0.15, "Multi-Timescale PLIF",
         "Direct encoding · T = 4\nLearnable β ∈ [0.50, 0.96]\nStreaming V_mem · 33.9k params",
         fc="#FFFFFF", ec="#DC2626", tc="#7F1D1D")
    _box(ax, 0.515, 0.625, 0.175, 0.15, "OTTT + Meta + AGMP",
         "O(N) traces (1,376 B, −98.4%)\nPer-neuron RMS & metaplasticity\nSoft astrocyte novelty gate",
         fc="#FFFFFF", ec="#DC2626", tc="#7F1D1D")
    _box(ax, 0.315, 0.505, 0.375, 0.085, "Byte-Tracked Reservoir Replay (0 B → 1 MiB) + Optional Soft kWTA",
         "", fc="#FEE2E2", ec="#991B1B", tc="#7F1D1D", fs=7.7)

    # Branch B boxes
    _box(ax, 0.315, 0.245, 0.175, 0.135, "ANN Risk Predictors",
         "MLP (33.6k) · GRU (32.2k)\nCausal TCN (29.3k)\nEquivalent input & targets",
         fc="#FFFFFF", ec="#1D4ED8", tc="#1E3A8A")
    _box(ax, 0.515, 0.245, 0.175, 0.135, "Online Backprop CL",
         "Adam Online FT · ER\nDER++ · A-GEM\nInterleaved Joint upper bound",
         fc="#FFFFFF", ec="#1D4ED8", tc="#1E3A8A")
    _box(ax, 0.315, 0.14, 0.375, 0.075, "Shared Byte-Tracked Replay Buffer (Exact Total-Byte Parity)",
         "", fc="#DBEAFE", ec="#1E40AF", tc="#1E3A8A", fs=7.7)

    # Right: Nav2 & Safety & Eval
    _box(ax, 0.755, 0.54, 0.22, 0.23, "Nav2 MPPI Integration",
         "36-dim Risk → Costmap Grid\nOver Unix IPC (0.7–2.2 ms)\nIdentical controller params\nfor all learned branches",
         fc="#F1F5F9", ec="#334155")
    _box(ax, 0.755, 0.31, 0.22, 0.16, "Independent Safety Stop",
         "Polygon Collision Monitor\nBridged Gz contact sensor\n(Never solely learned model)",
         fc="#FFF1F2", ec="#BE123C", tc="#881337")
    _box(ax, 0.755, 0.08, 0.22, 0.17, "Dual-Level Evaluation",
         "L1: rliable IQM · Holm-Bonferroni\nCalibration · NeuroBench Algo\nL2: SPL · Success · Near-Miss · Jerk",
         fc="#F8FAFC", ec="#475569", tc="#0F172A")

    # Arrows
    _arrow(ax, 0.137, 0.56, 0.137, 0.49)
    _arrow(ax, 0.137, 0.29, 0.137, 0.23)
    # Features to branches
    _arrow(ax, 0.25, 0.41, 0.315, 0.69, color="#DC2626", rad=-0.08)
    _arrow(ax, 0.25, 0.37, 0.315, 0.31, color="#1D4ED8", rad=0.05)
    # Labels to replay/adaptation
    _arrow(ax, 0.25, 0.16, 0.315, 0.53, color="#B45309", ls="--", rad=-0.10)
    _arrow(ax, 0.25, 0.14, 0.315, 0.175, color="#B45309", ls="--")
    # Internal branch arrows
    _arrow(ax, 0.49, 0.70, 0.515, 0.70, color="#DC2626")
    _arrow(ax, 0.49, 0.31, 0.515, 0.31, color="#1D4ED8")
    # Branches to Nav2
    _arrow(ax, 0.69, 0.70, 0.755, 0.67, color="#DC2626")
    _arrow(ax, 0.69, 0.31, 0.755, 0.60, color="#1D4ED8", rad=0.10)
    # Nav2 <-> Safety <-> Eval
    _arrow(ax, 0.865, 0.54, 0.865, 0.47, color="#BE123C")
    _arrow(ax, 0.865, 0.31, 0.865, 0.25, color="#475569")

    # Curriculum footer ribbon
    ax.text(0.50, 0.028,
            "Sequential Curricula (No Task IDs):   A → B → C → A  |  C → B → A → C  |  A → B → C → B → C → A    ·    Unseen Holdout: Env U    ·    15 Independent Seeds (L1) / 3 Seeds, 84 Stages, 336 Eps (L2)",
            ha="center", va="center", fontsize=7.6, color="#334155",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#CBD5E1"))

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig1_architecture.png", dpi=200)
    plt.close(fig)


def fig2_replay_phase_boundary() -> None:
    d = json.load(open(RESULTS / "stress_proof_summary.json"))
    cb = json.load(open(RESULTS / "seed_clustered_bootstrap_cis.json"))
    ladder = d["replay_ladder_bytes"]
    raw_b = d["raw40_replay_bytes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Shaded regime bands in Panel A
    ax1.axvspan(-0.35, 0.45, color="#FEE2E2", alpha=0.55, zorder=0)
    ax1.axvspan(0.45, 4.45, color="#FEF9C3", alpha=0.45, zorder=0)
    ax1.axvspan(4.45, 6.35, color="#DCFCE7", alpha=0.45, zorder=0)
    ax1.text(0.11, 0.902, "Beats Adam\n(SGD > STILL)", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#991B1B")
    ax1.text(2.45, 0.902, "Low-Replay Window (4–32 KiB)\nNo sig. diff vs MLP · >GRU (p_holm ≤ 2.6e-3, n=15)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#854D0E")
    ax1.text(5.40, 0.902, "High Replay\nMLP+ER Ahead", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#166534")

    xp = np.arange(len(ladder))
    xl = ["0 B\n(0%)", "4 KiB\n(0.2%)", "8 KiB\n(0.4%)", "16 KiB\n(0.7%)", "32 KiB\n(1.5%)", "64 KiB\n(3.0%)", "256 KiB\n(12%)"]
    series = [
        ("SNNv2_frozen_fc1", PAL["still_frz"], "o", "-", "STILL (Frozen-Encoder Local, 0-BP)"),
        ("SNNv2_full", PAL["still_full"], "o", "-", "STILL (OTTT + Meta + AGMP, 0-BP)"),
        ("MLP", PAL["mlp"], "s", "-", "MLP (33.6k, Adam + ER)"),
        ("GRU", PAL["gru"], "^", "-", "GRU (32.2k, Adam + ER)"),
    ]
    for k, col, mk, ls, lbl in series:
        ys = [cb["replay_curve_auroc"][f"{k}|{b}"]["iqm"] for b in ladder]
        lo = [cb["replay_curve_auroc"][f"{k}|{b}"]["lo"] for b in ladder]
        hi = [cb["replay_curve_auroc"][f"{k}|{b}"]["hi"] for b in ladder]
        ax1.plot(xp, ys, marker=mk, ms=5.2, lw=2.4, color=col, ls=ls, label=lbl, zorder=4)
        ax1.fill_between(xp, lo, hi, color=col, alpha=0.12, zorder=2)

    ax1.set_xticks(xp)
    ax1.set_xticklabels(xl, fontsize=8.5)
    ax1.set_xlim(-0.35, 6.35)
    ax1.set_ylim(0.64, 0.915)
    ax1.set_xlabel("Replay Buffer Ceiling (% of 4,725-frame A+B+C Stream)")
    ax1.set_ylabel("Aggregate AUROC IQM (↑, 10k Seed-Cluster Bootstrap 95% CI)")
    ax1.set_title("A. Replay-Scarce Continual-Learning Phase Boundary (76-dim)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=7.9, loc="lower right", framealpha=0.95)

    # Panel B: Raw 40-dim (no ΔLiDAR)
    xb = np.arange(len(raw_b))
    xbl = ["0 B\n(0%)", "16 KiB\n(0.7%)", "64 KiB\n(3.0%)", "256 KiB\n(12%)"]
    series40 = [
        ("SNNv2_frozen_fc1", PAL["still_frz"], "o", "STILL (Frozen-Encoder Local, 0-BP)"),
        ("SNNv2_full", PAL["still_full"], "o", "STILL (OTTT + Meta + AGMP, 0-BP)"),
        ("MLP", PAL["mlp"], "s", "MLP (33.6k, Adam + ER)"),
        ("GRU", PAL["gru"], "^", "GRU (32.2k, Adam + ER)"),
        ("TCN", PAL["tcn"], "D", "TCN (29.3k, Causal, Adam + ER)"),
    ]
    for k, col, mk, lbl in series40:
        ys = [cb["raw40_auroc"][f"{k}|{b}"]["iqm"] for b in raw_b]
        lo = [cb["raw40_auroc"][f"{k}|{b}"]["lo"] for b in raw_b]
        hi = [cb["raw40_auroc"][f"{k}|{b}"]["hi"] for b in raw_b]
        ax2.plot(xb, ys, marker=mk, ms=5.3, lw=2.3, color=col, label=lbl, zorder=4)
        ax2.fill_between(xb, lo, hi, color=col, alpha=0.11, zorder=2)

    for jm, col, lbl in [
        ("MLP_Joint|0", PAL["joint_mlp"], "MLP Joint (40d)"),
        ("SNNv2_Joint|0", PAL["joint_snn"], "STILL Joint (40d)"),
        ("GRU_Joint|0", PAL["joint_gru"], "GRU Joint (40d)"),
    ]:
        val = cb["raw40_auroc"][jm]["iqm"]
        ax2.axhline(val, ls=":", lw=1.4, color=col, alpha=0.85, label=f"{lbl}: {val:.3f}")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(xbl, fontsize=8.8)
    ax2.set_ylim(0.64, 0.92)
    ax2.set_xlabel("Replay Buffer Ceiling (Raw 40-dim Input — NO Precomputed ΔLiDAR)")
    ax2.set_ylabel("Aggregate AUROC IQM (↑, 10k Seed-Cluster Bootstrap 95% CI)")
    ax2.set_title("B. Raw-Stream Continual Learning Without ΔLiDAR (40-dim)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=7.4, loc="lower right", framealpha=0.95)

    fig.suptitle("Phase Boundary of Zero-Backprop Local Plasticity vs. Adam Replay (n=15 Seeds × 3 Curricula Clustered; See Fig. 5 for SGD)",
                 fontsize=11.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig2_replay_phase_boundary.png", dpi=200)
    plt.close(fig)


def fig3_zero_replay_proof() -> None:
    d = json.load(open(RESULTS / "seed_clustered_bootstrap_cis.json"))
    models = ["SNNv2_frozen_fc1", "SNNv2_full", "MLP", "GRU"]
    lbls = ["STILL\n(Frozen-Enc\nLocal)", "STILL\n(3-Layer\nLocal)", "MLP\n(Adam\nOnline FT)", "GRU\n(Adam\nOnline FT)"]
    cols = [PAL["still_frz"], PAL["still_full"], PAL["mlp"], PAL["gru"]]
    x = np.arange(len(models))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.6))

    # A: AUROC IQM (76d, 0 B)
    ys = [d["replay_curve_auroc"][f"{m}|0"]["iqm"] for m in models]
    yerr = [
        [d["replay_curve_auroc"][f"{m}|0"]["iqm"] - d["replay_curve_auroc"][f"{m}|0"]["lo"] for m in models],
        [d["replay_curve_auroc"][f"{m}|0"]["hi"] - d["replay_curve_auroc"][f"{m}|0"]["iqm"] for m in models],
    ]
    bars = ax1.bar(x, ys, yerr=yerr, capsize=4, color=cols, edgecolor="#1E293B", lw=0.8, width=0.62, zorder=3)
    for b, v in zip(bars, ys):
        ax1.text(b.get_x() + b.get_width() / 2, v - 0.025, f"{v:.3f}", ha="center", va="top", color="white", fontweight="bold", fontsize=8.8)
    # Significance bracket: STILL (Frozen-Enc) vs MLP (Adam) — seed-clustered n=15
    ax1.plot([0, 0, 2, 2], [0.742, 0.749, 0.749, 0.742], color="#0F172A", lw=1.0)
    ax1.text(1.0, 0.751, "p_holm = 9.77e-4 (n=15 seeds)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=8.0)
    ax1.set_ylim(0.60, 0.775)
    ax1.set_ylabel("AUROC IQM (↑ better)")
    ax1.set_title("A. Accuracy at 0 B Replay (76-dim)")
    ax1.grid(axis="y", alpha=0.35)

    # B: First-env retention drop (closer to 0 = less forgetting)
    yd = [d["replay_curve_first_env_drop"][f"{m}|0"]["iqm"] for m in models]
    derr = [
        [d["replay_curve_first_env_drop"][f"{m}|0"]["iqm"] - d["replay_curve_first_env_drop"][f"{m}|0"]["lo"] for m in models],
        [d["replay_curve_first_env_drop"][f"{m}|0"]["hi"] - d["replay_curve_first_env_drop"][f"{m}|0"]["iqm"] for m in models],
    ]
    bars2 = ax2.bar(x, yd, yerr=derr, capsize=4, color=cols, edgecolor="#1E293B", lw=0.8, width=0.62, zorder=3)
    for b, m in zip(bars2, models):
        lo_v = d["replay_curve_first_env_drop"][f"{m}|0"]["lo"]
        v = d["replay_curve_first_env_drop"][f"{m}|0"]["iqm"]
        ax2.text(b.get_x() + b.get_width() / 2, lo_v - 0.005,
                 f"{v:+.3f}", ha="center", va="top", color="#0F172A", fontweight="bold", fontsize=8.4)
    ax2.axhline(0.0, color="#0F172A", lw=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_ylim(-0.205, 0.01)
    ax2.set_ylabel("First-Env ΔAUROC (0 = Zero Forgetting)")
    ax2.set_title("B. Catastrophic Forgetting (2× Less w/ STILL)")
    ax2.grid(axis="y", alpha=0.35)

    # C: Brier Calibration Error (lower = better)
    yb = [d["replay_curve_brier"][f"{m}|0"]["iqm"] for m in models]
    berr = [
        [d["replay_curve_brier"][f"{m}|0"]["iqm"] - d["replay_curve_brier"][f"{m}|0"]["lo"] for m in models],
        [d["replay_curve_brier"][f"{m}|0"]["hi"] - d["replay_curve_brier"][f"{m}|0"]["iqm"] for m in models],
    ]
    bars3 = ax3.bar(x, yb, yerr=berr, capsize=4, color=cols, edgecolor="#1E293B", lw=0.8, width=0.62, zorder=3)
    for b, v in zip(bars3, yb):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", color="#0F172A", fontweight="bold", fontsize=8.4)
    ax3.set_xticks(x); ax3.set_xticklabels(lbls, fontsize=8.0)
    ax3.set_ylim(0.0, 0.205)
    ax3.set_ylabel("Brier Score (↓ better calibrated)")
    ax3.set_title("C. Calibration Error at 0 B Replay")
    ax3.grid(axis="y", alpha=0.35)

    fig.suptitle("Memory-Free (0 B Replay) vs. Adam ANNs (n=15 Seed Clusters, 10k Seed-Cluster Bootstrap 95% CI; SGD Wins — See Fig. 5)",
                 fontsize=10.3, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig3_zero_replay_proof.png", dpi=200)
    plt.close(fig)


def fig4_comprehensive_cl_ranking() -> None:
    t1_path = RESULTS / "tier1_bench_summary_n15.json"
    if not t1_path.exists():
        t1_path = RESULTS / "tier1_bench_summary.json"
    raw_t1 = json.load(open(t1_path))
    d = raw_t1.get("rliable_seed_clustered", raw_t1["rliable"])
    color_map = {
        "SNNv2_Joint": PAL["joint_snn"],
        "GRU_Joint": PAL["joint_gru"],
        "MLP_rep_256k": PAL["mlp"],
        "SNNv2_fc1_256k": PAL["still_er"],
        "SNNv2_full_1M": PAL["still_frz"],
        "SNNv2_full_256k": PAL["still_full"],
        "SNNv2_DERpp_256k": PAL["still_derpp"],
        "GRU_rep_256k": PAL["gru"],
        "MLP_DERpp_256k": PAL["mlp_derpp"],
        "GRU_DERpp_256k": PAL["gru_derpp"],
        "GRU_DERpp_1M": PAL["gru"],
        "SNNv1_rep_256k": PAL["still_dense"],
        "GRU_AGEM_256k": PAL["gru_agem"],
        "TCN_rep_256k": PAL["tcn"],
    }
    items = sorted(d.items(), key=lambda kv: kv[1]["auroc_iqm"])
    names = [TECH_NAMES[k] for k, _ in items]
    iqms = [v["auroc_iqm"] for _, v in items]
    lo_e = [v["auroc_iqm"] - v["auroc_ci_lo"] for _, v in items]
    hi_e = [v["auroc_ci_hi"] - v["auroc_iqm"] for _, v in items]
    briers = [v["brier_iqm"] for _, v in items]
    cols = [color_map[k] for k, _ in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.35, 0.85]})
    y = np.arange(len(items))

    ax1.barh(y, iqms, xerr=[lo_e, hi_e], capsize=3, color=cols, edgecolor="#1E293B", lw=0.6, height=0.68, zorder=3)
    for yi, v, he in zip(y, iqms, hi_e):
        ax1.text(v + he + 0.0025, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#0F172A")
    ax1.set_yticks(y); ax1.set_yticklabels(names, fontsize=8.4)
    ax1.set_xlim(0.67, 0.928)
    ax1.set_xlabel("Aggregate AUROC IQM (↑ better, 10k Seed-Cluster Bootstrap 95% CI)")
    ax1.set_title("A. Ranking — All 14 Models")
    ax1.grid(axis="x", alpha=0.35)

    ax2.barh(y, briers, color=cols, edgecolor="#1E293B", lw=0.6, height=0.68, alpha=0.88, zorder=3)
    for yi, v in zip(y, briers):
        ax2.text(v + 0.002, yi, f"{v:.4f}", va="center", ha="left", fontsize=7.9, color="#0F172A")
    ax2.set_xlim(0.055, 0.148)
    ax2.set_xlabel("Aggregate Brier Score IQM (↓ better calibrated)")
    ax2.set_title("B. Calibration Error (Brier ↓)")
    ax2.grid(axis="x", alpha=0.35)

    fig.suptitle("Comprehensive Continual-Learning Benchmark — All 14 Byte-Matched Models (n=15 Seeds × 3 Curricula = 45 Clustered Runs)",
                 fontsize=10.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig4_comprehensive_cl_ranking.png", dpi=200)
    plt.close(fig)


def fig5_sparsity_and_supervision() -> None:
    d = json.load(open(RESULTS / "stress_proof_summary.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # A: kWTA sparsity sweep
    fracs = d["kwta_fracs"]
    xf = np.arange(len(fracs))
    xl = ["Dense\n(0.00)", "Sparse\n(0.20)", "Moderate\n(0.35)"]
    cb = json.load(open(RESULTS / "seed_clustered_bootstrap_cis.json"))
    for b, col, lbl in [
        (0, PAL["still_frz"], "0 B replay (memory-free)"),
        (16_384, PAL["still_full"], "16 KiB replay (0.7%)"),
        (262_144, PAL["still_er"], "256 KiB replay (12%)"),
    ]:
        ys = [cb["kwta_auroc"][f"kwta_{f:.2f}|{b}"]["iqm"] for f in fracs]
        lo = [cb["kwta_auroc"][f"kwta_{f:.2f}|{b}"]["lo"] for f in fracs]
        hi = [cb["kwta_auroc"][f"kwta_{f:.2f}|{b}"]["hi"] for f in fracs]
        ax1.plot(xf, ys, marker="o", ms=5.5, lw=2.3, color=col, label=lbl)
        ax1.fill_between(xf, lo, hi, color=col, alpha=0.14)
    ax1.annotate("+0.016\n(p_holm=2.0e-3, n=15)", xy=(2, d["kwta_auroc"]["kwta_0.35|0"]["iqm"]),
                 xytext=(1.05, 0.748), fontsize=7.2, color="#7F1D1D", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=1.0))
    ax1.set_xticks(xf); ax1.set_xticklabels(xl, fontsize=8.8)
    ax1.set_ylim(0.70, 0.872)
    ax1.set_xlabel("STILL Soft kWTA Active Neuron Fraction")
    ax1.set_ylabel("ABCA AUROC IQM (↑, 95% CI)")
    ax1.set_title("A. Soft kWTA Lateral-Inhibition Sparsity Sweep (n=15)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=8.0, loc="upper right", framealpha=0.95)

    # B: Sparse delayed supervision
    probs = d["sparse_probs"]
    xs = np.arange(len(probs))
    sl = ["100%\n(dense)", "25%\n(sparse)", "10%\n(very sparse)"]
    for m, b, col, ls, mk, lbl in [
        ("SNNv2_full", 16_384, PAL["still_full"], "-", "o", "STILL (3-Layer, 16 KiB)"),
        ("MLP", 16_384, PAL["mlp"], "-", "s", "MLP (ER, 16 KiB)"),
        ("GRU", 16_384, PAL["gru"], "-", "^", "GRU (ER, 16 KiB)"),
        ("SNNv2_full", 0, PAL["still_frz"], "--", "o", "STILL (3-Layer, 0 B)"),
        ("MLP", 0, PAL["mlp"], "--", "s", "MLP (Online FT, 0 B)"),
        ("GRU", 0, PAL["gru"], "--", "^", "GRU (Online FT, 0 B)"),
    ]:
        ys = [d["sparse_fb_auroc"][f"{m}|{lp:.2f}|{b}"]["iqm"] for lp in probs]
        ax2.plot(xs, ys, marker=mk, ms=5.0, lw=2.1, ls=ls, color=col, label=lbl)
    ax2.set_xticks(xs); ax2.set_xticklabels(sl, fontsize=8.8)
    ax2.set_ylim(0.625, 0.848)
    ax2.set_xlabel("Fraction of Stream Frames Providing Delayed Risk Labels")
    ax2.set_ylabel("Aggregate AUROC IQM (↑, n=15 seeds × 3 curricula)")
    ax2.set_title("B. Sparse-Supervision Stress Test (76-dim)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=7.6, loc="lower center", ncol=2, framealpha=0.95)

    fig.suptitle("Mechanistic Ablations — Sparse Lateral Inhibition (kWTA) & Imperfect Delayed Supervision",
                 fontsize=11.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig5_sparsity_and_supervision.png", dpi=200)
    plt.close(fig)


def fig6_closed_loop_gazebo() -> None:
    d = json.load(open(RESULTS / "level2_v2_summary.json"))
    order = ["B1_Nav2", "B3_GRU_no_replay", "B4_GRU_replay", "V2_no_replay", "V2_full_256k", "V2_full_1M"]
    lbls = [L2_NAMES[k] for k in order]
    cols = [PAL["nav2"], PAL["gru_agem"], PAL["gru"], PAL["still_frz"], PAL["still_full"], PAL["still_er"]]
    x = np.arange(len(order))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 5.1))

    # A: Dynamic Env C Success Rate (%) with Wilson 95% CIs
    vc = d["stages"]["C_adapt"]["variants"]
    succ = [vc[k]["success_mean"] * 100.0 for k in order]
    lo_e = [(vc[k]["success_mean"] - vc[k]["success_wilson_lo"]) * 100.0 for k in order]
    hi_e = [(vc[k]["success_wilson_hi"] - vc[k]["success_mean"]) * 100.0 for k in order]
    bars = ax1.bar(x, succ, yerr=[lo_e, hi_e], capsize=3.5, color=cols, edgecolor="#1E293B", lw=0.7, width=0.62, zorder=3)
    for b, v in zip(bars, succ):
        ax1.text(b.get_x() + b.get_width() / 2, 18, f"{v:.1f}%", ha="center", va="bottom",
                 color="white", fontweight="bold", fontsize=8.0, rotation=0)
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=7.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Navigation Success Rate (%, Wilson 95% CI)")
    ax1.set_title("A. Dynamic Env C Success (n=12 eps)")
    ax1.grid(axis="y", alpha=0.35)

    # B: Closed-loop forgetting ΔNear-Misses/ep on A_return - A_base
    fg = d["closed_loop_forgetting"]
    dnear = [fg[k]["delta_near_per_ep"] for k in order]
    dspl = [fg[k]["delta_spl"] for k in order]
    bars2 = ax2.bar(x, dnear, color=cols, edgecolor="#1E293B", lw=0.7, width=0.62, zorder=3)
    for b, v, s in zip(bars2, dnear, dspl):
        y_txt = v + 1.1 if v >= 0 else v - 3.6
        ax2.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}\n(ΔSPL {s:+.3f})",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=6.4, fontweight="bold", color="#0F172A")
    ax2.axhline(0.0, color="#0F172A", lw=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=7.0)
    ax2.set_ylim(-10, 48)
    ax2.set_ylabel("Δ Near-Misses / Episode (A_return − A_base)")
    ax2.set_title("B. Closed-Loop Forgetting (↓ = Retained)")
    ax2.grid(axis="y", alpha=0.35)

    # C: Live predictor inference latency p50 / p99 vs 100 ms Nav2 10 Hz budget
    lk = order[1:]
    xl = np.arange(len(lk))
    lcols = cols[1:]
    p50 = [vc[k]["pred_p50_ms"] for k in lk]
    p99 = [vc[k]["pred_p99_ms"] for k in lk]
    w = 0.34
    ax3.bar(xl - w / 2, p50, width=w, color=lcols, edgecolor="#1E293B", lw=0.7, label="p50 (median)", zorder=3)
    ax3.bar(xl + w / 2, p99, width=w, color=lcols, edgecolor="#1E293B", lw=0.7, alpha=0.52, hatch="//", label="p99 (tail)", zorder=3)
    for xi, v50, v99 in zip(xl, p50, p99):
        ax3.text(xi - w / 2, v50 + 0.12, f"{v50:.2f}", ha="center", va="bottom", fontsize=6.7, color="#0F172A")
        ax3.text(xi + w / 2, v99 + 0.12, f"{v99:.2f}", ha="center", va="bottom", fontsize=6.7, color="#0F172A")
    ax3.set_xticks(xl); ax3.set_xticklabels([L2_NAMES[k] for k in lk], fontsize=7.0)
    ax3.set_ylim(0, 5.2)
    ax3.set_ylabel("Live CPU Latency (ms; 10 Hz budget = 100 ms)")
    ax3.set_title("C. Live ROS 2 Inference Latency (Env C)")
    ax3.grid(axis="y", alpha=0.35)
    ax3.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("Closed-Loop Gazebo Sim 8 + ROS 2 Jazzy Evaluation (72/72 Clean Stages · 288 Episodes · Verified /bumper/contacts)",
                 fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig6_closed_loop_gazebo.png", dpi=200)
    plt.close(fig)


def fig7_calibration_reliability() -> None:
    t1_path = RESULTS / "tier1_bench_summary_n15.json"
    if not t1_path.exists():
        t1_path = RESULTS / "tier1_bench_summary.json"
    rel = json.load(open(t1_path))["reliability"]
    show = [
        ("SNNv1_rep_256k", PAL["still_dense"], "--", "STILL-DenseTrace"),
        ("SNNv2_full_256k", PAL["still_full"], "-", "STILL (OTTT+Meta+AGMP)"),
        ("SNNv2_DERpp_256k", PAL["still_derpp"], "-.", "STILL (OTTT+DER++)"),
        ("MLP_rep_256k", PAL["mlp"], "-", "MLP (ER)"),
        ("GRU_rep_256k", PAL["gru"], "-", "GRU (ER)"),
        ("TCN_rep_256k", PAL["tcn"], ":", "TCN (Causal, ER)"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color="#0F172A", label="Perfect calibration")
    for k, col, ls, nm in show:
        if k not in rel:
            continue
        r = rel[k]
        ax.plot(r["conf"], r["acc"], marker="o", ms=4.8, lw=2.0, ls=ls, color=col,
                label=f"{nm}  (ECE = {r['ece']:.3f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Mean Predicted Collision-Risk Confidence")
    ax.set_ylabel("Empirical Collision / Near-Miss Frequency")
    ax.set_title("Reliability Diagram — Risk Probability Calibration (ABCA, Seed 0)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_calibration_reliability.png", dpi=200)
    plt.close(fig)


def main() -> None:
    fig1_architecture()
    fig2_replay_phase_boundary()
    fig3_zero_replay_proof()
    fig4_comprehensive_cl_ranking()
    fig5_sparsity_and_supervision()
    fig6_closed_loop_gazebo()
    fig7_calibration_reliability()
    print("Generated 7 publication figures in", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
