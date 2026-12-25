#!/usr/bin/env python3
"""Generate clean Phase 6 Level-2 closed-loop Nav2 MPPI comparison chart & sanity audit."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
L2 = REPO / "results" / "level2"
variants = ["B1_Nav2", "B4_GRU_replay", "B7_SNN_rep_only", "B8a_SNN_gate_only"]
colors = ["#64748b", "#2563eb", "#dc2626", "#d97706"]

nav_data = {}
wrk_data = {}
for v in variants:
    np_ = L2 / f"B_{v}_nav.json"
    wp_ = L2 / f"B_{v}_worker.json"
    if np_.exists():
        nav_data[v] = json.loads(np_.read_text())
    if wp_.exists():
        wrk_data[v] = json.loads(wp_.read_text())

present = [v for v in variants if v in nav_data]
x = np.arange(len(present))
cols = [colors[variants.index(v)] for v in present]

fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
fig.suptitle("Phase 6 Level-2 Closed-Loop Nav2 MPPI — Env B (Dynamic Obstacles, Gazebo UI, 4 Goals)", fontsize=12.5, fontweight="bold")

# 1. Success rate
axes[0, 0].bar(x, [nav_data[v]["summary"]["success_rate"] * 100.0 for v in present], color=cols)
axes[0, 0].set_ylabel("Success Rate (%)")
axes[0, 0].set_ylim(0, 105)
axes[0, 0].set_title("Goal Success Rate (↑ better)")

# 2. Near-misses (<0.30 m)
axes[0, 1].bar(x, [nav_data[v]["summary"]["total_near_misses"] for v in present], color=cols)
axes[0, 1].set_ylabel("Ticks < 0.30 m")
axes[0, 1].set_title("Near-Miss Ticks < 0.30 m (↓ better)")

# 3. Mean final distance to goal
axes[0, 2].bar(x, [nav_data[v]["summary"]["mean_final_dist_m"] for v in present], color=cols)
axes[0, 2].set_ylabel("Meters")
axes[0, 2].set_title("Mean Final Distance to Goal (↓ better)")

# 4. Mean linear jerk proxy
axes[1, 0].bar(x, [nav_data[v]["summary"]["mean_lin_jerk_proxy"] for v in present], color=cols)
axes[1, 0].set_ylabel("Mean |Δv|/Δt (m/s²)")
axes[1, 0].set_title("Motion Smoothness (↓ smoother)")

# 5. Independent safety monitor triggers
stops = [nav_data[v]["summary"]["total_cm_stop_ticks"] for v in present]
slows = [nav_data[v]["summary"]["total_cm_slow_ticks"] for v in present]
w = 0.36
axes[1, 1].bar(x - w / 2, stops, w, label="E-Stop ticks", color="#ef4444")
axes[1, 1].bar(x + w / 2, slows, w, label="Slowdown ticks", color="#f59e0b")
axes[1, 1].set_title("Independent collision_monitor Triggers")
axes[1, 1].set_ylabel("Count")
axes[1, 1].legend(fontsize=8)

# 6. Live worker latency p50 vs p99
w_pres = [v for v in present if v in wrk_data]
xw = np.arange(len(w_pres))
p50 = [wrk_data[v]["predict_latency_ms"]["p50"] for v in w_pres]
p99 = [wrk_data[v]["predict_latency_ms"]["p99"] for v in w_pres]
axes[1, 2].bar(xw - w / 2, p50, w, label="Predict p50", color="#0284c7")
axes[1, 2].bar(xw + w / 2, p99, w, label="Predict p99", color="#0f172a")
axes[1, 2].set_xticks(xw)
axes[1, 2].set_xticklabels(w_pres, rotation=22, ha="right", fontsize=8)
axes[1, 2].set_ylabel("Latency (ms)")
axes[1, 2].set_title("Live IPC Worker Latency (CPU 1-thread)")
axes[1, 2].legend(fontsize=8)
axes[1, 2].grid(True, axis="y", alpha=0.3)

for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]):
    ax.set_xticks(x)
    ax.set_xticklabels(present, rotation=22, ha="right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout(rect=[0, 0, 1, 0.95])
out_png = REPO / "results" / "phase6_level2_envB.png"
fig.savefig(out_png, dpi=140)
print(f"Saved {out_png}")

print("\n=== Automated Log Sanity Audit ===")
for v in present:
    lp = pathlib.Path(f"/tmp/still_l2_B_{v}.log")
    jumps = 0
    if lp.exists():
        jumps = lp.read_text(errors="ignore").count("Detected jump back in time")
    s = nav_data[v]["summary"]
    w_info = ""
    if v in wrk_data:
        wd = wrk_data[v]
        w_info = (
            f" | preds={wd['num_predictions']} adapts={wd['num_adaptations']}"
            f" | totalB={wd['memory_bytes']['total_bytes']}"
            f" | p50={wd['predict_latency_ms']['p50']:.2f}ms p99={wd['predict_latency_ms']['p99']:.2f}ms"
            f" | spars={wd['mean_sparsity']:.3f} gain={wd['mean_novelty_gain']:.2f}"
        )
    print(
        f"  {v:18s} | succ={s['success_rate']*100:5.1f}% | col={s['total_collisions']} "
        f"| near={s['total_near_misses']:2d} | path={s['mean_path_length_m']:.2f}m "
        f"| dist={s['mean_final_dist_m']:.2f}m | cm_stop={s['total_cm_stop_ticks']} "
        f"| tf_jumps={jumps}{w_info}"
    )
