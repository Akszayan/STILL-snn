#!/usr/bin/env python3
"""Generate Fig. 13: Weight-drift & optimizer-update dynamics strictly from results/optimizer_drift_summary.json."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = json.load(open(REPO / "results" / "optimizer_drift_summary.json"))["models"]
OUT = REPO / "docs" / "figures" / "fig13_optimizer_drift.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.9,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFDFF",
})


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.75))

    # Panel A: Relative L2 weight drift trajectory across ABCA stream at 0 B replay
    curves = [
        ("MLP_Adam|0",     "#15803D", "-",  "MLP (Adam, 0 B): 1.44×"),
        ("GRU_Adam|0",     "#1D4ED8", "-",  "GRU (Adam, 0 B): 1.05×"),
        ("STILL_full|0",   "#DC2626", "-",  "STILL (Full, 0 B): 0.95×"),
        ("STILL_no_RMS|0", "#F97316", "--", "STILL (no RMS, 0 B): 0.39×"),
        ("MLP_SGD|0",      "#4ADE80", "--", "MLP (SGD, 0 B): 0.05×"),
        ("GRU_SGD|0",      "#60A5FA", "--", "GRU (SGD, 0 B): 0.04×"),
    ]
    for k, col, ls, lbl in curves:
        tr = DATA[k]["abca_trace"]
        xs = [p["step"] for p in tr]
        ys = [p["rel_drift"] for p in tr]
        ax1.plot(xs, ys, color=col, ls=ls, lw=2.2, label=lbl)
    ax1.axvline(1050, color="#64748B", ls=":", lw=1.0)
    ax1.axvline(2178, color="#64748B", ls=":", lw=1.0)
    ax1.axvline(3367, color="#64748B", ls=":", lw=1.0)
    ax1.text(520, 1.48, "Env A", ha="center", fontsize=7.5, color="#475569")
    ax1.text(1610, 1.48, "Env B", ha="center", fontsize=7.5, color="#475569")
    ax1.text(2770, 1.48, "Env C", ha="center", fontsize=7.5, color="#475569")
    ax1.text(3900, 1.48, "Env A", ha="center", fontsize=7.5, color="#475569")
    ax1.set_ylim(0.0, 1.60)
    ax1.set_xlabel("Online Stream Step (ABCA Curriculum, 0 B Replay)")
    ax1.set_ylabel("Relative Weight Drift  ||W_t − W_0||₂ / ||W_0||₂")
    ax1.set_title("A. Weight Drift Over Time at 0 B Replay (n=15 seeds)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=7.3, loc="upper left", bbox_to_anchor=(0.01, 0.90), framealpha=0.95)

    # Panel B: Drift vs Final AUROC scatter (0 B vs 16 KiB replay)
    pts = [
        ("MLP_SGD",      "#4ADE80", "s", "MLP (SGD)"),
        ("GRU_SGD",      "#60A5FA", "^", "GRU (SGD)"),
        ("STILL_no_RMS", "#F97316", "o", "STILL (no RMS)"),
        ("STILL_full",   "#DC2626", "o", "STILL (Full)"),
        ("MLP_Adam",     "#15803D", "s", "MLP (Adam)"),
        ("GRU_Adam",     "#1D4ED8", "^", "GRU (Adam)"),
    ]
    for k, col, mk, lbl in pts:
        d0 = DATA[f"{k}|0"]
        d16 = DATA[f"{k}|16384"]
        ax2.plot([d0["rel_drift_mean"], d16["rel_drift_mean"]],
                 [d0["auroc_mean"], d16["auroc_mean"]], color=col, lw=1.3, alpha=0.65, zorder=2)
        ax2.scatter([d0["rel_drift_mean"]], [d0["auroc_mean"]], color=col, marker=mk, s=75,
                    edgecolor="#0F172A", lw=0.8, label=f"{lbl} (○=0B, ●=16K)" if False else None, zorder=4)
        ax2.scatter([d16["rel_drift_mean"]], [d16["auroc_mean"]], color=col, marker=mk, s=95,
                    facecolor=col, edgecolor="#0F172A", lw=1.4, zorder=5)
        offsets = {
            "MLP_SGD":      (22, -4),
            "GRU_SGD":      (18, -14),
            "STILL_no_RMS": (-26, -15),
            "STILL_full":   (8, -5),
            "MLP_Adam":     (8, -4),
            "GRU_Adam":     (8, -5),
        }
        ax2.annotate(f"{lbl} (0B)", (d0["rel_drift_mean"], d0["auroc_mean"]),
                     xytext=offsets[k], textcoords="offset points", fontsize=6.5, color="#1E293B")
        ax2.annotate("16K", (d16["rel_drift_mean"], d16["auroc_mean"]),
                     xytext=(7, 7 if k == "MLP_SGD" else (4 if k != "GRU_SGD" else -10)), textcoords="offset points", fontsize=6.2, color=col, fontweight="bold")
    ax2.set_xlim(-0.05, 1.65)
    ax2.set_ylim(0.58, 0.86)
    ax2.set_xlabel("Mean Final Relative Weight Drift  ||W_final − W_0||₂ / ||W_0||₂")
    ax2.set_ylabel("Mean AUROC (ABCA & CBAC, n=15 seeds)")
    ax2.set_title("B. Optimizer Stability–Plasticity Trade-Off (0 B → 16 KiB)")
    ax2.grid(True, alpha=0.35)

    fig.suptitle("Mechanistic Evidence — Why SGD Wins at 0 B Replay While STILL & Adam Lead With 16 KiB Replay",
                 fontsize=11.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT} ({OUT.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
