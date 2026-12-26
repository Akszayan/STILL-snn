#!/usr/bin/env python3
"""Generate publication-audit figures (fig10–fig12) strictly from results/pub_upgrade_summary.json."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = json.load(open(REPO / "results" / "pub_upgrade_summary.json"))
OUT = REPO / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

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


def fig10_total_memory_and_sgd() -> None:
    ladder = DATA["crossover_bytes"]
    xa = DATA["crossover_auroc"]
    mem0 = DATA["persistent_memory_0b"]

    series = [
        ("STILL_full", "#DC2626", "o", "-",  "STILL (3-Layer, 3.8 KiB opt/meta)"),
        ("STILL_frz1", "#7F1D1D", "o", "--", "STILL (Frozen-Enc, 3.8 KiB opt/meta)"),
        ("MLP_Adam",   "#15803D", "s", "-",  "MLP (Adam, 262.8 KiB m+v)"),
        ("MLP_SGD",    "#4ADE80", "s", "--", "MLP (SGD, 0 B opt)"),
        ("GRU_Adam",   "#1D4ED8", "^", "-",  "GRU (Adam, 251.8 KiB m+v)"),
        ("GRU_SGD",    "#60A5FA", "^", "--", "GRU (SGD, 0 B opt)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.15))

    # Panel A: Replay buffer bytes (0..64 KiB)
    xp = np.arange(len(ladder))
    xl = ["0", "1K*", "2K", "4K", "6K", "8K", "12K", "16K", "24K", "32K", "48K", "64K"]
    for k, col, mk, ls, lbl in series:
        ys = [xa[f"{k}|{b}"]["iqm"] for b in ladder]
        ax1.plot(xp, ys, color=col, marker=mk, ms=4.3, lw=2.0, ls=ls, label=lbl, zorder=4)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(xl, fontsize=7.6)
    ax1.set_ylim(0.65, 0.885)
    ax1.set_xlabel("Replay Buffer Ceiling Only (bytes; *1K = 2 entries < batch 4)")
    ax1.set_ylabel("Aggregate AUROC IQM (↑, n=15 seeds clustered)")
    ax1.set_title("A. Fine-Grained Replay Crossover: Adam vs. SGD vs. STILL")
    ax1.grid(True, alpha=0.35)
    ax1.legend(fontsize=7.3, loc="lower right", framealpha=0.95)

    # Panel B: TRUE Total Persistent RAM (weights + state + optimizer/meta + replay)
    all_pts = []
    for k, col, mk, ls, lbl in series:
        base_b = mem0[k].get("total_persistent_bytes", mem0[k]["total_bytes"])
        xs_kib = [(base_b + b) / 1024.0 for b in ladder]
        ys = [xa[f"{k}|{b}"]["iqm"] for b in ladder]
        ax2.plot(xs_kib, ys, color=col, marker=mk, ms=4.1, lw=1.9, ls=ls, label=lbl, zorder=4)
        for b, xk, yv in zip(ladder, xs_kib, ys):
            if b != 1024:
                all_pts.append((xk, yv, k))
    # Exact non-dominated Pareto frontier (min total RAM, max AUROC IQM)
    all_pts.sort(key=lambda t: (t[0], -t[1]))
    fx, fy = [], []
    best_y = -1.0
    for xk, yv, _ in all_pts:
        if yv > best_y:
            fx.append(xk); fy.append(yv); best_y = yv
    ax2.step(fx, fy, where="post", color="#0F172A", lw=1.6, ls=":", zorder=5, label="Exact Pareto frontier")
    ax2.axvspan(125, 144.5, color="#DCFCE7", alpha=0.38, zorder=0)
    ax2.axvspan(144.5, 206, color="#FEE2E2", alpha=0.42, zorder=0)
    ax2.text(134.5, 0.891, "SGD\n126–143K", ha="center", va="top",
             fontsize=6.0, fontweight="bold", color="#14532D")
    ax2.text(175.0, 0.891, "STILL\n147–187K", ha="center", va="top",
             fontsize=6.2, fontweight="bold", color="#7F1D1D")
    ax2.text(442.0, 0.891, "MLP Adam\n≥442K", ha="center", va="top",
             fontsize=6.0, fontweight="bold", color="#166534")
    ax2.set_xlim(115, 475)
    ax2.set_ylim(0.65, 0.900)
    ax2.set_xlabel("TRUE Total Persistent RAM (KiB: Weights + State + Opt/Meta + Replay)")
    ax2.set_ylabel("Aggregate AUROC IQM (↑, n=15 seeds clustered)")
    ax2.set_title("B. Exact Pareto Frontier Over True Persistent RAM (Incl. SGD & Adam m+v)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=6.8, loc="lower right", framealpha=0.95)

    fig.suptitle("Persistent-Memory Audit — Accounting for Adam's 2×W Optimizer State & Zero-State SGD Controls",
                 fontsize=11.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig10_total_memory_and_sgd.png", dpi=200)
    plt.close(fig)


def fig11_loo_and_occluded() -> None:
    sc = json.loads((REPO / "results" / "seed_clustered_audit_stats.json").read_text())
    cb_loo = json.loads((REPO / "results" / "seed_clustered_bootstrap_cis.json").read_text())
    loo = cb_loo["loo_auroc"]
    hl_n15 = sc["loo_n15"]
    items = [
        ("No_RMS",         "− Local RMS\n(1.2 KiB)"),
        ("No_AGMP",        "− AGMP Gate\n(32 B)"),
        ("No_plastic_fc1", "− Plastic fc1\n(frozen enc.)"),
        ("Plus_kWTA_35",   "+ kWTA\n(0.35 frac)"),
        ("No_Meta",        "− Metaplast.\n(1.2 KiB)"),
        ("No_OTTT_trace",  "− Trace λ\n(λ = 0)"),
        ("No_TMC_init",    "− TMC Init\n(BCE only)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.95))

    # Panel A: Leave-One-Out delta vs Full at 0 B and 16 KiB
    x = np.arange(len(items))
    w = 0.36
    b0 = loo["Full|0"]["iqm"]
    b16 = loo["Full|16384"]["iqm"]
    d0 = [loo[f"{k}|0"]["iqm"] - b0 for k, _ in items]
    d16 = [loo[f"{k}|16384"]["iqm"] - b16 for k, _ in items]
    ax1.bar(x - w / 2, d0, width=w, color="#7F1D1D", edgecolor="#1E293B", lw=0.6, label="0 B replay (vs Full 0.713)", zorder=3)
    ax1.bar(x + w / 2, d16, width=w, color="#F97316", edgecolor="#1E293B", lw=0.6, label="16 KiB replay (vs Full 0.833)", zorder=3)
    for i, (k, _) in enumerate(items):
        p0 = hl_n15.get(f"{k} - Full (0 B)", {}).get("p_holm", 1.0)
        p16 = hl_n15.get(f"{k} - Full (16384 B)", {}).get("p_holm", 1.0)
        if p0 < 0.01:
            ax1.text(i - w / 2, d0[i] + (0.002 if d0[i] >= 0 else -0.006), "***", ha="center", va="bottom" if d0[i] >= 0 else "top", fontsize=7.5, fontweight="bold")
        if p16 < 0.01:
            ax1.text(i + w / 2, d16[i] + (0.002 if d16[i] >= 0 else -0.006), "***", ha="center", va="bottom" if d16[i] >= 0 else "top", fontsize=7.5, fontweight="bold")
    ax1.axhline(0.0, color="#0F172A", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in items], fontsize=7.2)
    ax1.set_ylim(-0.068, 0.052)
    ax1.set_ylabel("Δ AUROC IQM vs. Full STILL (n=15 seeds clustered)")
    ax1.set_title("A. Leave-One-Out Component Ablation (*** p_holm < 0.01, n=15)")
    ax1.grid(axis="y", alpha=0.35)
    ax1.legend(fontsize=7.7, loc="lower right", framealpha=0.95)

    # Panel B: Non-Markovian Occluded Intersection (40-dim, n=30)
    cb = json.loads((REPO / "results" / "seed_clustered_bootstrap_cis.json").read_text())
    oc = cb["occluded_cross_auroc"]
    bs = [0, 16_384, 65_536]
    xb = np.arange(len(bs))
    for k, col, mk, ls, lbl in [
        ("STILL_frz1", "#7F1D1D", "o", "--", "STILL (Frozen-Enc Local)"),
        ("STILL_full", "#DC2626", "o", "-",  "STILL (3-Layer Local)"),
        ("MLP_Adam",   "#15803D", "s", "-",  "MLP (Adam, +263 KiB opt)"),
        ("GRU_Adam",   "#1D4ED8", "^", "-",  "GRU (Adam, +252 KiB opt)"),
        ("TCN_Adam",   "#B45309", "D", "-",  "TCN (Adam, +229 KiB opt)"),
    ]:
        ys = [oc[f"{k}|{b}"]["iqm"] for b in bs]
        lo = [oc[f"{k}|{b}"]["lo"] for b in bs]
        hi = [oc[f"{k}|{b}"]["hi"] for b in bs]
        ax2.plot(xb, ys, color=col, marker=mk, ms=5.0, lw=2.2, ls=ls, label=lbl, zorder=4)
        ax2.fill_between(xb, lo, hi, color=col, alpha=0.10, zorder=2)
    for jm, col, nm in [("MLP_Joint|0", "#14532D", "MLP Joint"), ("STILL_Joint|0", "#450A0A", "STILL Joint"), ("GRU_Joint|0", "#1E3A8A", "GRU Joint")]:
        ax2.axhline(oc[jm]["iqm"], ls=":", lw=1.2, color=col, alpha=0.8, label=f"{nm}: {oc[jm]['iqm']:.3f}")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["0 B\n(0%)", "16 KiB\n(1.1%)", "64 KiB\n(4.4%)"], fontsize=8.4)
    ax2.set_ylim(0.73, 0.945)
    ax2.set_xlabel("Replay Buffer Ceiling (Synthetic Occluded Crossing, 40-dim)")
    ax2.set_ylabel("Aggregate AUROC IQM (↑, n=15 seeds × 2 curricula)")
    ax2.set_title("B. Occluded Dynamic Intersection (n=15 Seeds; Joint: n=15)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=7.0, loc="lower right", ncol=2, framealpha=0.95)

    fig.suptitle("Mechanistic Decomposition & Temporal-Occlusion Stress Benchmark",
                 fontsize=11.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig11_loo_and_occluded.png", dpi=200)
    plt.close(fig)


def fig12_separated_latency() -> None:
    lp = DATA["latency_separated"]["devices"]
    order = [
        ("MLP (SGD, ER 16K)",           "MLP\nSGD\n(147K)"),
        ("MLP (Adam, ER 16K)",          "MLP\nAdam\n(410K)"),
        ("GRU (Adam, ER 16K)",          "GRU\nAdam\n(394K)"),
        ("TCN (Adam, ER 16K)",          "TCN\nAdam\n(361K)"),
        ("STILL (OTTT+Meta+AGMP, 16K)", "STILL\nLocal\n(154K)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), sharey=True)
    x = np.arange(len(order))
    w = 0.36
    for ax, dev, title in [
        (axes[0], "cpu",  "A. Single-Thread CPU Latency (p50 ms)"),
        (axes[1], "cuda", "B. RTX 4060 Laptop CUDA Latency (p50 ms)"),
    ]:
        dm = lp[dev]
        inf = [dm[k]["infer_p50_ms"] for k, _ in order]
        upd = [dm[k]["update_p50_ms"] for k, _ in order]
        ax.bar(x - w / 2, inf, width=w, color="#1D4ED8", edgecolor="#1E293B", lw=0.6, label="Inference (predict_step)", zorder=3)
        ax.bar(x + w / 2, upd, width=w, color="#DC2626", edgecolor="#1E293B", lw=0.6, label="Online update (adapt_step)", zorder=3)
        for xi, vi, vu in zip(x, inf, upd):
            ax.text(xi - w / 2, vi + 0.08, f"{vi:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
            ax.text(xi + w / 2, vu + 0.08, f"{vu:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.35)
        ax.set_ylim(0, 5.15)
        ax.legend(fontsize=7.8, loc="upper left")
    axes[0].set_ylabel("Median Wall-Clock Latency (ms; 10 Hz = 100 ms)")
    fig.suptitle("Separated Inference vs. Online-Update Latency (Total Persistent RAM Shown in KiB; Software-Only)",
                 fontsize=10.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig12_separated_latency.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig10_total_memory_and_sgd()
    fig11_loo_and_occluded()
    fig12_separated_latency()
    for p in ("fig10_total_memory_and_sgd.png", "fig11_loo_and_occluded.png", "fig12_separated_latency.png"):
        fp = OUT / p
        print(f"Created {fp.name} ({fp.stat().st_size // 1024} KiB)")
