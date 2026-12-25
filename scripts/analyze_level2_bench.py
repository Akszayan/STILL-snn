#!/usr/bin/env python3
"""Analyze multi-seed Level-2 closed-loop benchmark results, CIs, Wilcoxon tests & plots."""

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
BENCH = REPO / "results" / "level2_bench"
OUT_METRICS = REPO / "results" / "level2_bench_metrics.png"
OUT_TRAJS = REPO / "results" / "level2_bench_trajectories.png"
OUT_JSON = REPO / "results" / "level2_bench_summary.json"

VARIANTS = ["B1_Nav2", "B4_GRU_replay", "B7_SNN_rep_only", "B8a_SNN_gate_only"]
STAGES = [("B_adapt", "B"), ("C_adapt", "C"), ("A_return", "A")]
CMAP = {
    "B1_Nav2": "#64748b",
    "B4_GRU_replay": "#2563eb",
    "B7_SNN_rep_only": "#dc2626",
    "B8a_SNN_gate_only": "#d97706",
}


def ci95(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=np.float64)
    if a.size < 2:
        return 0.0
    sd = float(np.std(a, ddof=1))
    return float(student_t.ppf(0.975, df=a.size - 1) * sd / math.sqrt(a.size))


def sem(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=np.float64)
    if a.size < 2:
        return 0.0
    return float(np.std(a, ddof=1) / math.sqrt(a.size))


def wilson_ci95(vals: list[float], z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% binomial CI strictly bounded in [0, 1]."""
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    k = sum(1.0 for v in vals if v >= 0.5)
    p = k / n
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
    pat = f"{stage}_{env}_{variant}_s*_nav.json"
    files = sorted(BENCH.glob(pat))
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
        if obs["shape"] == "box":
            cx, cy, _ = obs["pos"]
            sx, sy, _ = obs["size"]
            yaw = obs.get("yaw", 0.0)
            if abs(abs(yaw) - math.pi / 2) < 0.2:
                sx, sy = sy, sx
            ax.add_patch(patches.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, facecolor="#94a3b8", edgecolor="#475569", alpha=0.85))
        elif obs["shape"] == "cylinder":
            cx, cy, _ = obs["pos"]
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
    summary: dict = {"stages": {}, "wilcoxon_episode_level": {}, "tf_jumps_total": 0}
    print("=== Level-2 Multi-Seed Research Benchmark Summary (Clean tf_jumps=0 Runs Only) ===")

    # Check A_base too if present
    stage_list = []
    if list(BENCH.glob("A_base_A_*_nav.json")):
        stage_list.append(("A_base", "A"))
    stage_list.extend(STAGES)

    for stage, env in stage_list:
        summary["stages"][stage] = {"env": env, "variants": {}}
        print(f"\n--- Stage: {stage} (Env {env}) ---")
        print(f"{'Variant':20s} {'Seeds':>5s} {'Eps':>4s} {'Succ% [W95%]':>16s} {'SPL [95%CI]':>17s} {'Col':>4s} {'Near/Ep':>8s} {'MinClr':>7s} {'Jerk':>7s} {'p50/p99(ms)':>13s} {'Spars':>6s}")

        ep_spl_by_var = {}
        ep_near_by_var = {}
        for v in VARIANTS:
            runs = load_stage_variant(stage, env, v)
            if not runs:
                continue
            all_eps = [ep for r in runs for ep in r["episodes"]]
            succs = [1.0 if ep["success"] else 0.0 for ep in all_eps]
            spls = [float(ep["spl"]) for ep in all_eps]
            nears = [float(ep["near_misses"]) for ep in all_eps]
            cols = [int(ep["collisions"]) for ep in all_eps]
            clrs = [float(ep["min_clearance_m"]) for ep in all_eps if ep["min_clearance_m"] >= 0]
            jerks = [float(ep["lin_jerk_proxy"]) for ep in all_eps]
            cm_st = sum(int(ep["cm_stop_ticks"]) for ep in all_eps)
            cm_sl = sum(int(ep["cm_slow_ticks"]) for ep in all_eps)
            ep_spl_by_var[v] = spls
            ep_near_by_var[v] = nears

            # Worker latency & sparsity across seeds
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

            succ_lo, succ_hi = wilson_ci95(succs)
            spl_mean = float(np.mean(spls))
            spl_ci = ci95(spls)
            spl_lo = max(0.0, spl_mean - spl_ci)
            spl_hi = min(1.0, spl_mean + spl_ci)
            near_mean = float(np.mean(nears))
            near_sem = sem(nears)
            near_lo = max(0.0, near_mean - near_sem)
            near_hi = near_mean + near_sem

            # Seed-level means (transparency alongside pooled episode-level)
            seed_succs = [float(np.mean([1.0 if ep["success"] else 0.0 for ep in r["episodes"]])) for r in runs]
            seed_spls = [float(np.mean([float(ep["spl"]) for ep in r["episodes"]])) for r in runs]
            seed_nears = [float(np.mean([float(ep["near_misses"]) for ep in r["episodes"]])) for r in runs]
            summary["tf_jumps_total"] += sum(int(r.get("tf_jumps", 0)) for r in runs)

            entry = {
                "num_seeds": len(runs),
                "num_episodes": len(all_eps),
                "success_mean": float(np.mean(succs)),
                "success_std": float(np.std(succs)),
                "success_ci95": ci95(succs),
                "success_wilson_lo": succ_lo,
                "success_wilson_hi": succ_hi,
                "seed_success_std": float(np.std(seed_succs, ddof=1)) if len(seed_succs) > 1 else 0.0,
                "spl_mean": spl_mean,
                "spl_std": float(np.std(spls)),
                "spl_ci95": spl_ci,
                "spl_ci95_lo": spl_lo,
                "spl_ci95_hi": spl_hi,
                "seed_spl_std": float(np.std(seed_spls, ddof=1)) if len(seed_spls) > 1 else 0.0,
                "total_collisions": int(sum(cols)),
                "mean_near_misses_per_ep": near_mean,
                "near_misses_sem": near_sem,
                "near_misses_lo": near_lo,
                "near_misses_hi": near_hi,
                "seed_near_std": float(np.std(seed_nears, ddof=1)) if len(seed_nears) > 1 else 0.0,
                "min_clearance_m": float(min(clrs)) if clrs else -1.0,
                "mean_lin_jerk": float(np.mean(jerks)),
                "total_cm_stop_ticks": int(cm_st),
                "total_cm_slow_ticks": int(cm_sl),
                "pred_p50_ms": float(np.mean(w_p50)) if w_p50 else 0.0,
                "pred_p99_ms": float(np.mean(w_p99)) if w_p99 else 0.0,
                "mean_sparsity": float(np.mean(w_sp)) if w_sp else 0.0,
                "mean_novelty_gain": float(np.mean(w_gain)) if w_gain else 1.0,
                "total_bytes": int(w_bytes[0]) if w_bytes else 0,
            }
            summary["stages"][stage]["variants"][v] = entry
            lat_str = f"{entry['pred_p50_ms']:.2f}/{entry['pred_p99_ms']:.2f}" if w_p50 else "-"
            print(
                f"{v:20s} {entry['num_seeds']:5d} {entry['num_episodes']:4d} "
                f"{entry['success_mean']*100:5.1f}%[{succ_lo*100:4.0f},{succ_hi*100:3.0f}] "
                f"{entry['spl_mean']:5.3f}[{spl_lo:4.2f},{spl_hi:4.2f}] "
                f"{entry['total_collisions']:4d} {entry['mean_near_misses_per_ep']:8.1f} "
                f"{entry['min_clearance_m']:7.2f} {entry['mean_lin_jerk']:7.3f} "
                f"{lat_str:>13s} {entry['mean_sparsity']:6.3f}"
            )

        # Paired Wilcoxon episode-level tests vs B1_Nav2 and B4_GRU_replay
        wt = {}
        for ref in ("B1_Nav2", "B4_GRU_replay"):
            if ref in ep_spl_by_var:
                for v in ("B4_GRU_replay", "B7_SNN_rep_only", "B8a_SNN_gate_only"):
                    if v != ref and v in ep_spl_by_var:
                        wt[f"{v}_vs_{ref}_spl"] = safe_wilcoxon(ep_spl_by_var[v], ep_spl_by_var[ref])
                        wt[f"{v}_vs_{ref}_near"] = safe_wilcoxon(ep_near_by_var[v], ep_near_by_var[ref])
        summary["wilcoxon_episode_level"][stage] = wt

    # Closed-loop forgetting delta (A_return - A_base)
    summary["closed_loop_forgetting"] = {}
    if "A_base" in summary["stages"] and "A_return" in summary["stages"]:
        print("\n--- Closed-Loop Forgetting Delta (ΔA = A_return - A_base; positive SPL/Succ & negative Near = retention/gain) ---")
        print(f"{'Variant':20s} {'ΔSucc(pp)':>10s} {'ΔSPL':>8s} {'ΔNear/Ep':>9s} {'ΔJerk':>8s}")
        for v in VARIANTS:
            base = summary["stages"]["A_base"]["variants"].get(v)
            ret = summary["stages"]["A_return"]["variants"].get(v)
            if base and ret:
                d_succ = (ret["success_mean"] - base["success_mean"]) * 100.0
                d_spl = ret["spl_mean"] - base["spl_mean"]
                d_near = ret["mean_near_misses_per_ep"] - base["mean_near_misses_per_ep"]
                d_jerk = ret["mean_lin_jerk"] - base["mean_lin_jerk"]
                summary["closed_loop_forgetting"][v] = {
                    "delta_success_pp": float(d_succ),
                    "delta_spl": float(d_spl),
                    "delta_near_per_ep": float(d_near),
                    "delta_lin_jerk": float(d_jerk),
                }
                print(f"{v:20s} {d_succ:+10.1f} {d_spl:+8.3f} {d_near:+9.1f} {d_jerk:+8.3f}")

    # Print Wilcoxon summary clearly
    print("\n--- Paired Wilcoxon Signed-Rank Tests (episode-level) ---")
    for st, wt in summary["wilcoxon_episode_level"].items():
        if not wt:
            continue
        print(f"Stage {st}:")
        for k, val in wt.items():
            print(f"  {k:38s} n={val['n']:2d}  diff={val['mean_diff']:+7.3f}  p={val['p_value']:.4f}")

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT_JSON}")

    # Plot 1: Multi-stage metrics with bounded Wilson 95% CI / clipped 95% CI / SEM
    n_st = len(stage_list)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    n_seeds_max = max(
        (d["num_seeds"] for s, _ in stage_list for d in summary["stages"][s]["variants"].values()),
        default=1,
    )
    n_eps_max = max(
        (d["num_episodes"] for s, _ in stage_list for d in summary["stages"][s]["variants"].values()),
        default=4,
    )
    fig.suptitle(
        f"STILL Level-2 Closed-Loop Research Benchmark (Gazebo UI, n={n_seeds_max} seeds, {n_eps_max} eps/stage/model)",
        fontsize=12,
        fontweight="bold",
    )
    x = np.arange(n_st)
    pres_vars = [v for v in VARIANTS if any(v in summary["stages"][s]["variants"] for s, _ in stage_list)]
    w = 0.78 / max(len(pres_vars), 1)
    for vi, v in enumerate(pres_vars):
        offs = x + (vi - (len(pres_vars) - 1) / 2.0) * w
        sm, sl, sh = [], [], []
        splm, spll, splh = [], [], []
        nm, nml, nmh = [], [], []
        for s, _ in stage_list:
            d = summary["stages"][s]["variants"].get(v, {})
            m = d.get("success_mean", 0.0) * 100.0
            sm.append(m)
            sl.append(max(0.0, m - d.get("success_wilson_lo", 0.0) * 100.0))
            sh.append(max(0.0, d.get("success_wilson_hi", 0.0) * 100.0 - m))

            spm = d.get("spl_mean", 0.0)
            splm.append(spm)
            spll.append(max(0.0, spm - d.get("spl_ci95_lo", 0.0)))
            splh.append(max(0.0, d.get("spl_ci95_hi", 0.0) - spm))

            nmm = d.get("mean_near_misses_per_ep", 0.0)
            nm.append(nmm)
            nml.append(max(0.0, nmm - d.get("near_misses_lo", 0.0)))
            nmh.append(max(0.0, d.get("near_misses_hi", 0.0) - nmm))

        axes[0].bar(offs, sm, w, yerr=[sl, sh], capsize=2.8, error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"}, color=CMAP[v], label=v)
        axes[1].bar(offs, splm, w, yerr=[spll, splh], capsize=2.8, error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"}, color=CMAP[v], label=v)
        axes[2].bar(offs, nm, w, yerr=[nml, nmh], capsize=2.8, error_kw={"elinewidth": 1.1, "ecolor": "#1e293b"}, color=CMAP[v], label=v)

    axes[0].set_title("Goal Success Rate % (↑, Wilson 95% CI)")
    axes[0].set_ylim(0, 108)
    axes[1].set_title("SPL — Path Efficiency (↑, 95% CI clipped [0,1])")
    axes[1].set_ylim(0, 1.08)
    axes[2].set_title("Mean Near-Miss Ticks / Ep < 0.3m (↓, ±SEM)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n(Env {e})" for s, e in stage_list])
        ax.grid(True, axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=len(pres_vars), fontsize=9, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(OUT_METRICS, dpi=140)
    print(f"Saved {OUT_METRICS}")

    # Plot 2: Real closed-loop trajectory overlays (Env B & Env C, all clean seeds)
    plot_envs = [("B_adapt", "B"), ("C_adapt", "C")]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.3))
    fig.suptitle(f"Closed-Loop Robot Trajectories (All Clean Seeds, n={n_seeds_max}, Reset-to-Spawn Trials)", fontsize=12, fontweight="bold")
    for ci, (st, ek) in enumerate(plot_envs):
        ax = axes[ci]
        draw_env_bg(ax, ek)
        ax.set_title(f"Stage {st} (Env {ek})")
        for v in VARIANTS:
            runs = load_stage_variant(st, ek, v)
            first = True
            for r in runs:
                is_s0 = int(r.get("seed", 0)) == 0
                alpha = 0.78 if is_s0 else 0.42
                lw = 1.6 if is_s0 else 1.2
                for ep in r["episodes"]:
                    tr = ep.get("traj", [])
                    if len(tr) >= 2:
                        arr = np.asarray(tr)
                        ax.plot(arr[:, 0], arr[:, 1], color=CMAP[v], alpha=alpha, linewidth=lw, label=v if first else None)
                        first = False
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=6, fontsize=8.5, frameon=True)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(OUT_TRAJS, dpi=140)
    print(f"Saved {OUT_TRAJS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
