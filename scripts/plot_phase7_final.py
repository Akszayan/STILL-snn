#!/usr/bin/env python3
"""Generate final Phase 7 calibrated Level-2 comparison chart (Env B & Env C) + TF-jump audit."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
CAL = REPO / "results" / "level2_cal"

env_specs = [
    ("B", ["B1_Nav2", "B4_GRU_replay", "B7_SNN_rep_only", "B8a_SNN_gate_only"]),
    ("C", ["B1_Nav2", "B4_GRU_replay", "B7_SNN_rep_only"]),
]
cmap = {
    "B1_Nav2": "#64748b",
    "B4_GRU_replay": "#2563eb",
    "B7_SNN_rep_only": "#dc2626",
    "B8a_SNN_gate_only": "#d97706",
}

fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
fig.suptitle(
    "STILL Phase 7 — Calibrated Level-2 Closed-Loop Nav2 MPPI (Gazebo UI, ≤391 KiB, n=1 seed pilot)",
    fontsize=12.5, fontweight="bold",
)

print("=== Phase 7 Calibrated Level-2 Audit (Env B & Env C) ===")
for row, (ek, variants) in enumerate(env_specs):
    present = []
    navs = {}
    for v in variants:
        p = CAL / f"{ek}_{v}_nav.json"
        if p.exists():
            navs[v] = json.loads(p.read_text())
            present.append(v)
    x = np.arange(len(present))
    cols = [cmap[v] for v in present]

    axes[row, 0].bar(x, [navs[v]["summary"]["success_rate"] * 100.0 for v in present], color=cols)
    axes[row, 0].set_ylim(0, 105)
    axes[row, 0].set_ylabel(f"Env {ek} — Success (%)")
    axes[row, 0].set_title(f"Env {ek}: Goal Success Rate (↑ better)")

    axes[row, 1].bar(x, [navs[v]["summary"]["total_near_misses"] for v in present], color=cols)
    axes[row, 1].set_ylabel("Ticks < 0.30 m")
    axes[row, 1].set_title(f"Env {ek}: Near-Miss Ticks (↓ better)")

    axes[row, 2].bar(x, [navs[v]["summary"]["mean_final_dist_m"] for v in present], color=cols)
    axes[row, 2].set_ylabel("Meters")
    axes[row, 2].set_title(f"Env {ek}: Mean Final Dist to Goal (↓ better)")

    for c in range(3):
        axes[row, c].set_xticks(x)
        axes[row, c].set_xticklabels(present, rotation=20, ha="right", fontsize=8.5)
        axes[row, c].grid(True, axis="y", alpha=0.3)

    print(f"\n--- Env {ek} ---")
    for v in present:
        s = navs[v]["summary"]
        lp = pathlib.Path(f"/tmp/still_l2_{ek}_{v}.log")
        tf_j = lp.read_text(errors="ignore").count("Detected jump back in time") if lp.exists() else -1
        wp = CAL / f"{ek}_{v}_worker.json"
        w_str = ""
        if wp.exists():
            wd = json.loads(wp.read_text())
            w_str = (
                f" | preds={wd['num_predictions']} adapts={wd['num_adaptations']}"
                f" | p50={wd['predict_latency_ms']['p50']:.2f}ms p99={wd['predict_latency_ms']['p99']:.2f}ms"
                f" | totalB={wd['memory_bytes']['total_bytes']} | spars={wd['mean_sparsity']:.3f}"
            )
        print(
            f"  {v:18s} | succ={s['success_rate']*100:5.1f}% | col={s['total_collisions']} "
            f"| near={s['total_near_misses']:3d} | path={s['mean_path_length_m']:.2f}m "
            f"| dist={s['mean_final_dist_m']:.2f}m | cm_stop={s['total_cm_stop_ticks']} "
            f"cm_slow={s['total_cm_slow_ticks']} | tf_jumps={tf_j}{w_str}"
        )

fig.tight_layout(rect=[0, 0, 1, 0.95])
out_png = REPO / "results" / "phase7_level2_summary.png"
fig.savefig(out_png, dpi=140)
print(f"\nSaved {out_png}")
