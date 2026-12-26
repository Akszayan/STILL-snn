#!/usr/bin/env python3
"""Generate two extra paper-specific visual elements (clean technical nomenclature):
  - docs/figures/fig8_component_ablation.png   (ABCA/CBAC/ABCBCA ablation, n=15 seeds)
  - docs/figures/fig9_sim_and_trajectories.png (Gazebo Sim 8 snapshot + Env B/C trajectories)
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import analyze_level2_v2 as al2

OUT = REPO / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
GZ_SHOT = pathlib.Path(
    "/home/akszayan/.gemini/antigravity/brain/ee61c850-3586-4e9d-bcd0-0813e3bb3385/.user_uploaded/media_1798048561304_9024a39e.png"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFDFF",
})


def make_ablation() -> None:
    d = json.load(open(REPO / "results" / "level1_v2_summary.json"))
    order = [
        ("GRU_rep_256k",    "GRU (ER)",         "#1D4ED8"),
        ("SNNv1_rep_256k",  "DenseTrace\n(T=8)","#94A3B8"),
        ("SNNv2_base_256k", "STILL\n(fc1 frz)", "#FCA5A5"),
        ("SNNv2_fc1_256k",  "STILL\n(OTTT-ER)", "#F97316"),
        ("SNNv2_erbp_256k", "STILL\n(eRBP fb)", "#F59E0B"),
        ("SNNv2_kwta_256k", "STILL\n(kWTA)",    "#A855F7"),
        ("SNNv2_full_256k", "STILL\n(Full)",    "#DC2626"),
        ("SNNv2_delta_256k","STILL\n(δ-rate)",  "#0D9488"),
        ("SNNv2_T8_256k",   "STILL\n(T=8)",     "#7F1D1D"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), sharey=True)
    x = np.arange(len(order))
    for ax, cname in zip(axes, ["ABCA", "CBAC", "ABCBCA"]):
        ms = d["curricula"][cname]["models"]
        ys = [ms[k]["auroc_aa_mean"] for k, _, _ in order]
        es = [ms[k]["auroc_aa_std"] for k, _, _ in order]
        cs = [c for _, _, c in order]
        ax.bar(x, ys, yerr=es, capsize=2.8, color=cs, edgecolor="#1E293B", lw=0.6, width=0.68, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=6.6, rotation=28, ha="right")
        ax.set_title(f"{cname} (n=15 seeds)")
        ax.set_ylim(0.74, 0.945)
        ax.grid(axis="y", alpha=0.32)
    axes[0].set_ylabel("Mean Continual AUROC (↑, ±1 SD)")
    fig.suptitle("Component-Level Architectural Ablation at Matched Byte Budget (256 KiB Replay)",
                 fontsize=11.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig8_component_ablation.png", dpi=200)
    plt.close(fig)


def make_sim_and_trajs() -> None:
    fig = plt.figure(figsize=(13.6, 4.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.0], wspace=0.18)

    # Panel A: Real Gazebo Sim 8 arena snapshot
    ax0 = fig.add_subplot(gs[0])
    img = Image.open(GZ_SHOT)
    w, h = img.size
    crop = img.crop((int(w * 0.02), int(h * 0.22), int(w * 0.96), int(h * 0.85)))
    ax0.imshow(crop)
    ax0.set_xticks([]); ax0.set_yticks([])
    for sp in ax0.spines.values():
        sp.set_edgecolor("#334155"); sp.set_linewidth(1.0)
    ax0.set_title("A. Gazebo Sim 8 Arena & TorQ-R1")

    labels = {
        "B1_Nav2": "Nav2 MPPI (83.3% C)",
        "B3_GRU_no_replay": "GRU FT 0B (100% C)",
        "B4_GRU_replay": "GRU ER 256K (100% C)",
        "B4_MLP_replay": "MLP ER 256K (91.7% C)",
        "V2_no_replay": "STILL 0B (100% C)",
        "V2_full_256k": "STILL 256K (100% C)",
        "V2_full_1M": "STILL 1M (100% C)",
    }
    colors = {
        "B1_Nav2": "#64748B",
        "B3_GRU_no_replay": "#93C5FD",
        "B4_GRU_replay": "#1D4ED8",
        "B4_MLP_replay": "#15803D",
        "V2_no_replay": "#FCA5A5",
        "V2_full_256k": "#DC2626",
        "V2_full_1M": "#7F1D1D",
    }
    variants_all7 = [
        "B1_Nav2", "B3_GRU_no_replay", "B4_GRU_replay", "B4_MLP_replay",
        "V2_no_replay", "V2_full_256k", "V2_full_1M",
    ]

    for idx, (stage, env_key, title) in enumerate([
        ("B_adapt", "B", "B. Dynamic Arena — Env B (3 Movers)"),
        ("C_adapt", "C", "C. Complex Arena — Env C (6 Movers + Noise)"),
    ], start=1):
        ax = fig.add_subplot(gs[idx])
        al2.draw_env_bg(ax, env_key)
        for v in variants_all7:
            runs = al2.load_stage_variant(stage, env_key, v)
            first = True
            for r in runs:
                for ep in r.get("episodes", []):
                    pts = ep.get("traj", [])
                    if len(pts) < 2:
                        continue
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    ax.plot(xs, ys, color=colors[v], lw=1.0, alpha=0.55,
                            label=(labels[v] if (first and idx == 1) else None))
                    first = False
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        if idx == 1:
            ax.set_ylabel("y (m)")

    handles, lbls = fig.axes[1].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, fontsize=7.4, frameon=True,
               bbox_to_anchor=(0.54, 0.005))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.89, bottom=0.25)
    fig.savefig(OUT / "fig9_sim_and_trajectories.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_ablation()
    make_sim_and_trajs()
    for p in ("fig8_component_ablation.png", "fig9_sim_and_trajectories.png"):
        fp = OUT / p
        print(f"Created {fp.name} ({fp.stat().st_size // 1024} KiB)")
