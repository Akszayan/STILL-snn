#!/usr/bin/env python3
"""Regenerate docs/figures/fig6_closed_loop_gazebo.png with ALL 7 controllers (incl. B4_MLP_replay, 336 eps)."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = json.load(open(REPO / "results/level2_all7_summary.json"))
OUT = REPO / "docs/figures/fig6_closed_loop_gazebo.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFDFF",
})


def main() -> None:
    order = ["B1_Nav2", "B3_GRU_no_replay", "B4_GRU_replay", "B4_MLP_replay", "V2_no_replay", "V2_full_256k", "V2_full_1M"]
    lbls = [
        "Nav2 MPPI\nClassical",
        "GRU\nOnline FT\n(0 B)",
        "GRU\nAdam+ER\n(256K)",
        "MLP\nAdam+ER\n(256K)",
        "STILL\nLocal\n(0 B)",
        "STILL\nLocal+ER\n(256K)",
        "STILL\nLocal+ER\n(1M)",
    ]
    cols = ["#64748B", "#60A5FA", "#1D4ED8", "#15803D", "#7F1D1D", "#DC2626", "#EA580C"]
    x = np.arange(len(order))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 5.0))

    # A: Env C Success (%)
    vc = DATA["C_adapt"]
    succ = [vc[k]["succ"] for k in order]
    bars = ax1.bar(x, succ, color=cols, edgecolor="#1E293B", lw=0.7, width=0.64, zorder=3)
    for b, v in zip(bars, succ):
        ax1.text(b.get_x() + b.get_width() / 2, v - 8.5, f"{v:.1f}%", ha="center", va="top",
                 color="white", fontweight="bold", fontsize=7.0)
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=6.6)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Navigation Success Rate (%, n=12 eps)")
    ax1.set_title("A. Dynamic Env C Success Rate")
    ax1.grid(axis="y", alpha=0.35)

    # B: Closed-loop forgetting ΔNear/ep on A_return - A_base
    ab, ar = DATA["A_base"], DATA["A_return"]
    dnear = [ar[k]["near_ep"] - ab[k]["near_ep"] for k in order]
    dspl = [ar[k]["spl"] - ab[k]["spl"] for k in order]
    bars2 = ax2.bar(x, dnear, color=cols, edgecolor="#1E293B", lw=0.7, width=0.64, zorder=3)
    for b, v, s in zip(bars2, dnear, dspl):
        yt = v + 1.0 if v >= 0 else v - 1.2
        ax2.text(b.get_x() + b.get_width() / 2, yt, f"{v:+.1f}\n(ΔSPL\n{s:+.3f})",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=5.8, fontweight="bold", color="#0F172A")
    ax2.axhline(0.0, color="#0F172A", lw=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=6.6)
    ax2.set_ylim(-11, 49)
    ax2.set_ylabel("Δ Near-Misses / Ep (A_return − A_base)")
    ax2.set_title("B. Closed-Loop Forgetting (↓ = Retained)")
    ax2.grid(axis="y", alpha=0.35)

    # C: Live ROS 2 predictor latency (p50 / p99 ms)
    lk = order[1:]
    xl = np.arange(len(lk))
    lc = cols[1:]
    p50 = [vc[k]["p50"] for k in lk]
    p99 = [vc[k]["p99"] for k in lk]
    w = 0.36
    ax3.bar(xl - w / 2, p50, width=w, color=lc, edgecolor="#1E293B", lw=0.7, label="p50 (median)", zorder=3)
    ax3.bar(xl + w / 2, p99, width=w, color=lc, edgecolor="#1E293B", lw=0.7, alpha=0.52, hatch="//", label="p99 (tail)", zorder=3)
    for xi, v50, v99 in zip(xl, p50, p99):
        ax3.text(xi - w / 2, v50 + 0.1, f"{v50:.2f}", ha="center", va="bottom", fontsize=6.2)
        ax3.text(xi + w / 2, v99 + 0.1, f"{v99:.2f}", ha="center", va="bottom", fontsize=6.2)
    ax3.set_xticks(xl); ax3.set_xticklabels(lbls[1:], fontsize=6.6)
    ax3.set_ylim(0, 5.1)
    ax3.set_ylabel("Live CPU Latency (ms; 10 Hz budget = 100 ms)")
    ax3.set_title("C. Live ROS 2 Inference Latency (Env C)")
    ax3.grid(axis="y", alpha=0.35)
    ax3.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("Closed-Loop Gazebo Sim 8 + ROS 2 Jazzy Evaluation — All 7 Controllers (84/84 Clean Stages · 336 Episodes)",
                 fontsize=11.1, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"Updated {OUT} ({OUT.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
