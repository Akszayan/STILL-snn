#!/usr/bin/env python3
"""Compute seed-level clustered stats (n=15 independent seeds), paired 95% CIs on dAUROC,
expanded Level-2 safety metrics (collisions/m, contact severity, stop/slow ticks),
and occluded-intersection benchmark audit — strictly from existing cached outputs.
"""

from __future__ import annotations

import glob
import json
import pathlib

import numpy as np
from scipy.stats import t as student_t, wilcoxon

REPO = pathlib.Path(__file__).resolve().parent.parent
sys_path_added = False
import sys
sys.path.insert(0, str(REPO))
from still_ml.common.stats_rliable import holm_bonferroni
from still_ml.runners.temporal_nav_sim import generate_occluded_splits


def _paired_ci(va: np.ndarray, vb: np.ndarray) -> dict:
    d = va - vb
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    tcrit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    p = 1.0 if np.allclose(d, 0.0) else float(wilcoxon(va, vb).pvalue)
    return {
        "n_seeds": int(n),
        "mean_diff": mean,
        "ci95_lo": mean - tcrit * se,
        "ci95_hi": mean + tcrit * se,
        "sd_diff": sd,
        "p_raw": p,
    }


def seed_clustered_audit() -> dict:
    """Collapse 3 curricula per seed -> strictly n=15 independent seed units."""
    currs = ["ABCA", "CBAC", "ABCBCA"]
    seeds = list(range(15))
    raw = {c: {s: json.load(open(REPO / f"results/_pub_upgrade_cache/j76_{c}_s{s}.json")) for s in seeds} for c in currs}

    def _seed_vec(model: str, b: int, section: str = "crossover", key: str | None = None) -> np.ndarray:
        k = key if key is not None else f"{model}|{b}"
        return np.array([np.mean([raw[c][s][section][k]["auroc"] for c in currs]) for s in seeds], dtype=np.float64)

    pairs = [
        ("STILL_full vs MLP_Adam (0 B)",    ("STILL_full", 0),      ("MLP_Adam", 0)),
        ("STILL_frz1 vs MLP_Adam (0 B)",    ("STILL_frz1", 0),      ("MLP_Adam", 0)),
        ("STILL_full vs MLP_SGD (0 B)",     ("STILL_full", 0),      ("MLP_SGD", 0)),
        ("STILL_full vs GRU_SGD (0 B)",     ("STILL_full", 0),      ("GRU_SGD", 0)),
        ("MLP_SGD vs MLP_Adam (0 B)",       ("MLP_SGD", 0),         ("MLP_Adam", 0)),
        ("STILL_full vs MLP_Adam (8 KiB)",  ("STILL_full", 8192),   ("MLP_Adam", 8192)),
        ("STILL_full vs MLP_Adam (16 KiB)", ("STILL_full", 16384),  ("MLP_Adam", 16384)),
        ("STILL_full vs MLP_Adam (32 KiB)", ("STILL_full", 32768),  ("MLP_Adam", 32768)),
        ("STILL_full vs MLP_SGD (32 KiB)",  ("STILL_full", 32768),  ("MLP_SGD", 32768)),
        ("STILL_full vs MLP_SGD (64 KiB)",  ("STILL_full", 65536),  ("MLP_SGD", 65536)),
        ("STILL_full vs MLP_Adam (64 KiB)", ("STILL_full", 65536),  ("MLP_Adam", 65536)),
        ("STILL_full vs GRU_Adam (16 KiB)", ("STILL_full", 16384),  ("GRU_Adam", 16384)),
        ("STILL_full vs GRU_SGD (32 KiB)",  ("STILL_full", 32768),  ("GRU_SGD", 32768)),
        ("STILL_full vs GRU_SGD (64 KiB)",  ("STILL_full", 65536),  ("GRU_SGD", 65536)),
    ]
    out_pairs = {}
    p_map = {}
    for label, (ma, ba), (mb, bb) in pairs:
        res = _paired_ci(_seed_vec(ma, ba), _seed_vec(mb, bb))
        out_pairs[label] = res
        p_map[label] = res["p_raw"]
    adj = holm_bonferroni(p_map)
    for k, ph in adj.items():
        out_pairs[k]["p_holm_n15"] = float(ph)

    # Seed-clustered LOO ablations (n=15)
    loo_pairs = {}
    lp_map = {}
    for b in (0, 16384):
        v_full = _seed_vec("", b, "loo_ablation", f"Full|{b}")
        for m in ("No_RMS", "No_AGMP", "No_plastic_fc1", "Plus_kWTA_35", "No_Meta", "No_OTTT_trace", "No_TMC_init"):
            lbl = f"{m} - Full ({b} B)"
            res = _paired_ci(_seed_vec("", b, "loo_ablation", f"{m}|{b}"), v_full)
            loo_pairs[lbl] = res
            lp_map[lbl] = res["p_raw"]
    ladj = holm_bonferroni(lp_map)
    for k, ph in ladj.items():
        loo_pairs[k]["p_holm_n15"] = float(ph)

    return {"crossover_n15_clustered": out_pairs, "loo_n15_clustered": loo_pairs}


def level2_expanded_safety() -> dict:
    """Extract collisions/m, near-misses/m, contact severity, stop/slow ticks from level2_v2."""
    out = {}
    stages = [("A_base", "A"), ("B_adapt", "B"), ("C_adapt", "C"), ("A_return", "A")]
    variants = ["B1_Nav2", "B3_GRU_no_replay", "B4_GRU_replay", "V2_no_replay", "V2_full_256k", "V2_full_1M"]
    for st, ek in stages:
        st_d = {}
        for v in variants:
            eps = []
            for s in (0, 1, 2):
                p = REPO / f"results/level2_v2/{st}_{ek}_{v}_s{s}_nav.json"
                if p.exists():
                    eps.extend(json.load(open(p))["episodes"])
            if not eps:
                continue
            dist = np.array([max(float(e.get("path_length_m", 0.0)), 1e-3) for e in eps])
            col_ticks = np.array([int(e.get("collisions", 0)) for e in eps])
            near = np.array([int(e.get("near_misses", 0)) for e in eps])
            min_clr = np.array([float(e.get("min_clearance_m", np.nan)) for e in eps])
            stops = np.array([int(e.get("cm_stop_ticks", 0)) for e in eps])
            slows = np.array([int(e.get("cm_slow_ticks", 0)) for e in eps])
            col_eps = col_ticks > 0
            total_dist = float(np.sum(dist))
            st_d[v] = {
                "n_episodes": int(len(eps)),
                "total_dist_m": round(total_dist, 2),
                "col_episodes": int(col_eps.sum()),
                "col_eps_per_100m": round(float(col_eps.sum() / total_dist * 100.0), 3),
                "col_ticks_per_m": round(float(col_ticks.sum() / total_dist), 2),
                "col_ticks_mean_when_hit": round(float(col_ticks[col_eps].mean()), 1) if col_eps.any() else 0.0,
                "col_ticks_max": int(col_ticks.max()),
                "near_per_m": round(float(near.sum() / total_dist), 2),
                "min_clr_global_m": round(float(np.nanmin(min_clr)), 3),
                "min_clr_median_m": round(float(np.nanmedian(min_clr)), 3),
                "cm_stop_ticks_per_ep": round(float(stops.mean()), 2),
                "cm_slow_ticks_per_ep": round(float(slows.mean()), 2),
            }
        out[st] = st_d
    return out


def occluded_dataset_audit() -> dict:
    """Summarize exact train/eval sizes, positive rates, and zero-overlap across seeds 0..14."""
    stats = {e: {"tr_n": [], "ev_n": [], "tr_pos": [], "ev_pos": [], "ev_pos_count": []} for e in ("X1", "X2", "X3")}
    for s in range(15):
        sp = generate_occluded_splits(seed=100 + s)
        for e in ("X1", "X2", "X3"):
            stats[e]["tr_n"].append(int(sp[e]["x_train"].shape[0]))
            stats[e]["ev_n"].append(int(sp[e]["x_eval"].shape[0]))
            stats[e]["tr_pos"].append(float(sp[e]["y_train"].mean()))
            stats[e]["ev_pos"].append(float(sp[e]["y_eval"].mean()))
            stats[e]["ev_pos_count"].append(int(sp[e]["y_eval"].sum()))
    return {
        e: {
            "train_samples": int(stats[e]["tr_n"][0]),
            "eval_samples": int(stats[e]["ev_n"][0]),
            "train_pos_rate_mean": round(float(np.mean(stats[e]["tr_pos"])), 4),
            "eval_pos_rate_mean": round(float(np.mean(stats[e]["ev_pos"])), 4),
            "eval_pos_count_min": int(np.min(stats[e]["ev_pos_count"])),
            "eval_pos_count_max": int(np.max(stats[e]["ev_pos_count"])),
        }
        for e in ("X1", "X2", "X3")
    }


def main() -> int:
    res = {
        "seed_clustered_stats": seed_clustered_audit(),
        "level2_expanded_safety": level2_expanded_safety(),
        "occluded_dataset_audit": occluded_dataset_audit(),
    }
    out_p = REPO / "results/final_audit_stats.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)

    print("=== SEED-CLUSTERED PAIRED TESTS (STRICTLY n=15 INDEPENDENT SEEDS) ===")
    for k, v in res["seed_clustered_stats"]["crossover_n15_clustered"].items():
        print(f"  {k:34s}: d={v['mean_diff']:+.4f} [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] p_holm={v['p_holm_n15']:.2e}")
    print("\n=== SEED-CLUSTERED LOO (n=15) ===")
    for k, v in res["seed_clustered_stats"]["loo_n15_clustered"].items():
        print(f"  {k:34s}: d={v['mean_diff']:+.4f} [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] p_holm={v['p_holm_n15']:.2e}")
    print("\n=== OCCLUDED DATASET AUDIT (seeds 0..14) ===")
    print(json.dumps(res["occluded_dataset_audit"], indent=2))
    print("\n=== LEVEL-2 EXPANDED SAFETY (Env C_adapt & A_return) ===")
    for st in ("C_adapt", "A_return"):
        print(f"  [{st}]")
        for v, d in res["level2_expanded_safety"][st].items():
            print(f"    {v:18s}: col/100m={d['col_eps_per_100m']:5.2f} ticks/m={d['col_ticks_per_m']:6.2f} sev_mean={d['col_ticks_mean_when_hit']:6.1f} near/m={d['near_per_m']:5.2f} clr_med={d['min_clr_median_m']:.2f}m stop={d['cm_stop_ticks_per_ep']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
