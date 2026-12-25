#!/usr/bin/env python3
"""Analyze upgraded Level-2 v2 multi-seed benchmark (real physics, AMCL, footprint, real bumper)."""

from __future__ import annotations

import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t, wilcoxon
import yaml

REPO = pathlib.Path(__file__).resolve().parent.parent
BENCH = REPO / "results" / "level2_v2"
OUT_METRICS = REPO / "results" / "level2_v2_metrics.png"
OUT_TRAJS = REPO / "results" / "level2_v2_trajectories.png"
OUT_JSON = REPO / "results" / "level2_v2_summary.json"

VARIANTS = ["B1_Nav2", "B3_GRU_no_replay", "B4_GRU_replay", "V2_no_replay", "V2_full_256k", "V2_full_1M"]
STAGES = [("A_base", "A"), ("B_adapt", "B"), ("C_adapt", "C"), ("A_return", "A")]
CMAP = {
    "B1_Nav2": "#64748b",
    "B3_GRU_no_replay": "#93c5fd",
    "B4_GRU_replay": "#2563eb",
    "V2_no_replay": "#fca5a5",
    "V2_full_256k": "#dc2626",
    "V2_full_1M": "#7f1d1d",
}


def ci95(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=np.float64)
    if a.size < 2:
        return 0.0
    return float(student_t.ppf(0.975, df=a.size - 1) * float(np.std(a, ddof=1)) / math.sqrt(a.size))


def sem(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=np.float64)
    return 0.0 if a.size < 2 else float(np.std(a, ddof=1) / math.sqrt(a.size))


def wilson_ci95(vals: list[float], z: float = 1.959963984540054) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    p = sum(1.0 for v in vals if v >= 0.5) / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def safe_wilcoxon(a: list[float], b: list[float]) -> dict[str, float]:
    n = min(len(a), len(b))
    if n < 2:
        return {"n": n, "mean_diff": float(np.mean(a) - np.mean(b)) if a and b else float("nan"), "p_value": float("nan")}
    aa, bb = np.asarray(a[:n]), np.asarray(b[:n])
    diff = aa - bb
    if np.allclose(diff, 0.0):
        return {"n": n, "mean_diff": 0.0, "p_value": 1.0}
    try:
        res = wilcoxon(aa, bb)
        return {"n": n, "mean_diff": float(diff.mean()), "p_value": float(res.pvalue)}
    except ValueError:
        return {"n": n, "mean_diff": float(diff.mean()), "p_value": float("nan")}


def load_stage_variant(stage: str, env: str, variant: str) -> list[dict]:
    files = sorted(BENCH.glob(f"{stage}_{env}_{variant}_s*_nav.json"))
    out = []
    for f in files:
        d = json.loads(f.read_text())
        if d.get("tf_jumps", 0) == 0 and d.get("summary", {}).get("num_rejected", 0) == 0:
            out.append(d)
    return out


def draw_env_bg(ax, env_key: str) -> None:
    cfg = yaml.safe_load((REPO / "configs" / "env" / f"{env_key}.yaml").read_text())
    w, h = cfg["arena_size"]
    ax.set_xlim(-w / 2 - 0.3, w / 2 + 0.3)
    ax.set_ylim(-h / 2 - 0.3, h / 2 + 0.3)
    ax.add_patch(patches.Rectangle((-w / 2, -h / 2), w, h, fill=False, edgecolor="#334155", linewidth=2))
    for obs in cfg.get("static_obstacles", []):
        cx, cy, _ = obs["pos"]
        if obs["shape"] == "box":
            sx, sy, _ = obs["size"]
            yaw = obs.get("yaw", 0.0)
            if abs(abs(yaw) - math.pi / 2) < 0.2:
                sx, sy = sy, sx
            ax.add_patch(patches.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, facecolor="#94a3b8", edgecolor="#475569", alpha=0.85))
        else:
            ax.add_patch(patches.Circle((cx, cy), obs["radius"], facecolor="#4ade80", edgecolor="#166534", alpha=0.8))
    for dyn in cfg.get("dynamic_obstacles", []):
        wps = np.asarray(dyn["waypoints"], dtype=np.float64)
        ax.plot(wps[:, 0], wps[:, 1], linestyle="--", color="#ef4444", alpha=0.45, linewidth=1.2)
        ax.add_patch(patches.Circle((wps[0, 0], wps[0, 1]), dyn["radius"], facecolor="#ef4444", alpha=0.35))
    sx, sy = cfg["spawn_pose"][:2]
    ax.scatter([sx], [sy], marker="s", s=70, color="#0f172a", zorder=6, label="Spawn")
    gs = np.asarray(cfg["goals"][:4])
    ax.scatter(gs[:, 0], gs[:, 1], marker="*", s=110, color="#16a34a", zorder=6, label="Goals")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)


def main() -> int:
    summary: dict = {"stages": {}, "wilcoxon_episode_level": {}, "closed_loop_forgetting": {}, "tf_jumps_total": 0}
    print("=== Level-2 v2 Research Benchmark (Upgraded Physics + AMCL + Footprint + Real Bumper) ===")

    for stage, env in STAGES:
        summary["stages"][stage] = {"env": env, "variants": {}}
        print(f"\n--- Stage: {stage} (Env {env}) ---")
        print(f"{'Variant':18s} {'Seeds':>5s} {'Eps':>4s} {'Succ% [W95%]':>16s} {'SPL [95%CI]':>17s} {'Col':>4s} {'Near/Ep':>8s} {'MinClr':>7s} {'Jerk':>7s} {'p50/p99(ms)':>13s} {'Bytes':>9s}")
        ep_spl, ep_near = {}, {}
        for v in VARIANTS:
            runs = load_stage_variant(stage, env, v)
            if not runs:
                continue
            all_eps = [ep for r in runs for ep in r["episodes"]]
            succs = [1.0 if ep["success"] else 0.0 for ep in all_eps]
            spls = [float(ep["spl"]) for ep in all_eps]
            nears = [float(ep["near_misses"]) for ep in all_eps]
            cols = [int(ep["collisions"]) for ep in all_eps]
            col_eps = sum(1 for c in cols if c > 0)
            clrs = [float(ep["min_clearance_m"]) for ep in all_eps if ep["min_clearance_m"] >= 0]
            jerks = [float(ep["lin_jerk_proxy"]) for ep in all_eps]
            ep_spl[v] = spls
            ep_near[v] = nears
            summary["tf_jumps_total"] += sum(int(r.get("tf_jumps", 0)) for r in runs)

            w_p50, w_p99, w_sp, w_gain, w_bytes = [], [], [], [], []
            for r in runs:
                wp = BENCH / f"{stage}_{env}_{v}_s{r['seed']}_worker.json"
                if wp.exists():
                    wd = json.loads(wp.read_text())
                    w_p50.append(wd["predict_latency_ms"]["p50"])
                    w_p99.append(wd["predict_latency_ms"]["p99"])
                    w_sp.append(wd["mean_sparsity"])
                    w_gain.append(wd["mean_novelty_gain"])
                    w_bytes.append(wd["memory_bytes"]["total_bytes"])

            slo, shi = wilson_ci95(succs)
            spm = float(np.mean(spls))
            spc = ci95(spls)
            entry = {
                "num_seeds": len(runs),
                "num_episodes": len(all_eps),
                "success_mean": float(np.mean(succs)),
                "success_wilson_lo": slo,
                "success_wilson_hi": shi,
                "spl_mean": spm,
                "spl_ci95_lo": max(0.0, spm - spc),
                "spl_ci95_hi": min(1.0, spm + spc),
                "total_collisions": int(sum(cols)),
                "collision_episodes": int(col_eps),
                "collision_ep_rate": float(col_eps / max(len(all_eps), 1)),
                "mean_near_misses_per_ep": float(np.mean(nears)),
                "near_misses_sem": sem(nears),
                "min_clearance_m": float(min(clrs)) if clrs else -1.0,
                "mean_lin_jerk": float(np.mean(jerks)),
                "pred_p50_ms": float(np.mean(w_p50)) if w_p50 else 0.0,
                "pred_p99_ms": float(np.mean(w_p99)) if w_p99 else 0.0,
                "mean_sparsity": float(np.mean(w_sp)) if w_sp else 0.0,
                "mean_novelty_gain": float(np.mean(w_gain)) if w_gain else 1.0,
                "total_bytes": int(w_bytes[0]) if w_bytes else 0,
            }
            summary["stages"][stage]["variants"][v] = entry
            lat_str = f"{entry['pred_p50_ms']:.2f}/{entry['pred_p99_ms']:.2f}" if w_p50 else "-"
            print(
                f"{v:18s} {entry['num_seeds']:5d} {entry['num_episodes']:4d} "
                f"{entry['success_mean']*100:5.1f}%[{slo*100:4.0f},{shi*100:3.0f}] "
                f"{spm:5.3f}[{entry['spl_ci95_lo']:4.2f},{entry['spl_ci95_hi']:4.2f}] "
                f"{col_eps:2d}/{len(all_eps):<2d} {entry['mean_near_misses_per_ep']:8.1f} "
                f"{entry['min_clearance_m']:7.2f} {entry['mean_lin_jerk']:7.3f} "
                f"{lat_str:>13s} {entry['total_bytes']:9d}"
            )

        wt = {}
        for a, b in [("V2_full_256k", "B4_GRU_replay"), ("V2_full_1M", "B4_GRU_replay"), ("V2_no_replay", "B3_GRU_no_replay"), ("V2_full_256k", "B1_Nav2"), ("B4_GRU_replay", "B1_Nav2")]:
            if a in ep_spl and b in ep_spl:
                wt[f"{a}_vs_{b}_spl"] = safe_wilcoxon(ep_spl[a], ep_spl[b])
                wt[f"{a}_vs_{b}_near"] = safe_wilcoxon(ep_near[a], ep_near[b])
        summary["wilcoxon_episode_level"][stage] = wt

    print("\n--- Closed-Loop Forgetting Delta (ΔA = A_return - A_base) ---")
    for v in VARIANTS:
        b0 = summary["stages"]["A_base"]["variants"].get(v)
        r0 = summary["stages"]["A_return"]["variants"].get(v)
        if b0 and r0:
            ds = (r0["success_mean"] - b0["success_mean"]) * 100.0
            dp = r0["spl_mean"] - b0["spl_mean"]
            dn = r0["mean_near_misses_per_ep"] - b0["mean_near_misses_per_ep"]
            summary["closed_loop_forgetting"][v] = {"delta_succ_pp": ds, "delta_spl": dp, "delta_near_per_ep": dn}
            print(f"  {v:18s} | ΔSucc={ds:+6.1f} pp | ΔSPL={dp:+6.3f} | ΔNear/Ep={dn:+6.1f}")

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT_JSON}")

    pres = [v for v in VARIANTS if any(v in summary["stages"][s]["variants"] for s, _ in STAGES)]
    n_seeds_max = max((d["num_seeds"] for s, _ in STAGES for d in summary["stages"][s]["variants"].values()), default=1)
    n_eps_max = max((d["num_episodes"] for s, _ in STAGES for d in summary["stages"][s]["variants"].values()), default=4)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    fig.suptitle(f"STILL Level-2 v2 Closed-Loop Benchmark (Real Physics + AMCL + Footprint, n={n_seeds_max} seeds, {n_eps_max} eps/stage)", fontsize=12, fontweight="bold")
    x = np.arange(len(STAGES))
    w = 0.82 / max(len(pres), 1)
    for vi, v in enumerate(pres):
        offs = x + (vi - (len(pres) - 1) / 2.0) * w
        sm, sl, sh, spm, spl, sph, nm, nms = [], [], [], [], [], [], [], []
        for s, _ in STAGES:
            d = summary["stages"][s]["variants"].get(v, {})
            m = d.get("success_mean", 0.0) * 100.0
            sm.append(m); sl.append(max(0.0, m - d.get("success_wilson_lo", 0.0) * 100.0)); sh.append(max(0.0, d.get("success_wilson_hi", 0.0) * 100.0 - m))
            sp = d.get("spl_mean", 0.0)
            spm.append(sp); spl.append(max(0.0, sp - d.get("spl_ci95_lo", 0.0))); sph.append(max(0.0, d.get("spl_ci95_hi", 0.0) - sp))
            nm.append(d.get("mean_near_misses_per_ep", 0.0)); nms.append(d.get("near_misses_sem", 0.0))
        axes[0].bar(offs, sm, w, yerr=[sl, sh], capsize=2.2, error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"}, color=CMAP[v], label=v)
        axes[1].bar(offs, spm, w, yerr=[spl, sph], capsize=2.2, error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"}, color=CMAP[v], label=v)
        axes[2].bar(offs, nm, w, yerr=[np.minimum(nm, nms), nms], capsize=2.2, error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"}, color=CMAP[v], label=v)
    axes[0].set_title("Goal Success Rate % (↑, Wilson 95% CI)"); axes[0].set_ylim(0, 108)
    axes[1].set_title("SPL — Path Efficiency (↑, 95% CI [0,1])"); axes[1].set_ylim(0, 1.08)
    axes[2].set_title("Mean Near-Miss Ticks / Ep < 0.3m (↓, ±SEM)")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(Env {e})" for s, e in STAGES]); ax.grid(True, axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=len(pres), fontsize=8.5, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(OUT_METRICS, dpi=140)
    print(f"Saved {OUT_METRICS}")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.3))
    fig.suptitle(f"Level-2 v2 Closed-Loop Robot Trajectories (n={n_seeds_max} seeds, Upgraded Physics)", fontsize=12, fontweight="bold")
    for ci, (st, ek) in enumerate([("B_adapt", "B"), ("C_adapt", "C")]):
        ax = axes[ci]; draw_env_bg(ax, ek); ax.set_title(f"Stage {st} (Env {ek})")
        for v in pres:
            runs = load_stage_variant(st, ek, v)
            first = True
            for r in runs:
                for ep in r["episodes"]:
                    tr = ep.get("traj", [])
                    if len(tr) >= 2:
                        arr = np.asarray(tr)
                        ax.plot(arr[:, 0], arr[:, 1], color=CMAP[v], alpha=0.55, linewidth=1.4, label=v if first else None)
                        first = False
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, fontsize=8.2, frameon=True)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(OUT_TRAJS, dpi=140)
    print(f"Saved {OUT_TRAJS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
