#!/usr/bin/env python3
"""Recompute ALL paired Wilcoxon signed-rank tests and 95% CIs on strictly independent
n=15 seed-level units (clustering curricula per seed BEFORE testing).

Reads raw per-seed caches without altering any original experiment data:
  - results/_stress_cache/{ABCA,CBAC,ABCBCA}_s{0..14}.json
  - results/_pub_upgrade_cache/j76_{ABCA,CBAC,ABCBCA}_s{0..14}.json
  - results/_pub_upgrade_cache/jx_{X1231,X3213}_s{0..14}.json
  - results/level2_v2/*_nav.json (84 stage files, 336 episodes)

Outputs:
  - results/seed_clustered_audit_stats.json
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
STRESS = ROOT / "results" / "_stress_cache"
PUB = ROOT / "results" / "_pub_upgrade_cache"
L2 = ROOT / "results" / "level2_v2"
OUT = ROOT / "results" / "seed_clustered_audit_stats.json"

SEEDS = list(range(15))
CURRICULA_3 = ["ABCA", "CBAC", "ABCBCA"]
CURRICULA_X = ["X1231", "X3213"]
MIN_EXACT_P_N15 = 2.0 / (2.0 ** 15)  # 6.103515625e-5


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def paired_n15_test(a_vals: Sequence[float], b_vals: Sequence[float]) -> Dict:
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    assert len(a) == 15 and len(b) == 15, f"Expected n=15 seeds, got {len(a)}, {len(b)}"
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = sd_d / math.sqrt(len(d))
    tcrit = float(student_t.ppf(0.975, df=len(d) - 1))
    ci_lo = mean_d - tcrit * se_d
    ci_hi = mean_d + tcrit * se_d
    nonzero = int(np.sum(np.abs(d) > 0))
    if nonzero == 0:
        stat, p_raw = 0.0, 1.0
    else:
        res = wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="exact")
        stat, p_raw = float(res.statistic), float(res.pvalue)
        assert p_raw >= MIN_EXACT_P_N15 - 1e-12, (
            f"Impossible exact two-sided p={p_raw} for n={nonzero}<=15!"
        )
    return {
        "n_seeds": 15,
        "n_nonzero": nonzero,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "W": stat,
        "p_raw": p_raw,
    }


def apply_holm(family: List[Tuple[str, Dict]]) -> Dict[str, Dict]:
    ps = [item[1]["p_raw"] for item in family]
    adj = holm_bonferroni(ps)
    out = {}
    for (name, rec), ph in zip(family, adj):
        rec = dict(rec)
        rec["p_holm"] = ph
        rec["m_family"] = len(family)
        out[name] = rec
    return out


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load _stress_cache (15 seeds x 3 curricula)
    # ------------------------------------------------------------------
    stress = {
        (c, s): json.loads((STRESS / f"{c}_s{s}.json").read_text())
        for c in CURRICULA_3 for s in SEEDS
    }

    def stress_seed_mean(section: str, key: str, metric: str = "auroc") -> List[float]:
        return [
            float(np.mean([stress[(c, s)][section][key][metric] for c in CURRICULA_3]))
            for s in SEEDS
        ]

    # Family A: replay_curve (76-dim) — STILL vs MLP/GRU (Adam) across all budgets
    fam_rc_pairs = []
    for b in [0, 4096, 8192, 16384, 32768, 65536, 262144]:
        fam_rc_pairs.append((f"SNNv2_full vs MLP ({b} B)", f"SNNv2_full|{b}", f"MLP|{b}"))
        fam_rc_pairs.append((f"SNNv2_full vs GRU ({b} B)", f"SNNv2_full|{b}", f"GRU|{b}"))
    fam_rc_pairs.append(("SNNv2_frz1 vs MLP (0 B)", "SNNv2_frozen_fc1|0", "MLP|0"))
    fam_rc_pairs.append(("SNNv2_frz1 vs GRU (0 B)", "SNNv2_frozen_fc1|0", "GRU|0"))
    fam_rc = apply_holm([
        (name, paired_n15_test(stress_seed_mean("replay_curve", a), stress_seed_mean("replay_curve", b)))
        for name, a, b in fam_rc_pairs
    ])

    # Family B: raw40 (40-dim, no dLiDAR)
    fam_r40_pairs = [
        ("SNNv2_frz1 vs MLP (0 B)", "SNNv2_frozen_fc1|0", "MLP|0"),
        ("SNNv2_frz1 vs GRU (0 B)", "SNNv2_frozen_fc1|0", "GRU|0"),
        ("SNNv2_frz1 vs TCN (0 B)", "SNNv2_frozen_fc1|0", "TCN|0"),
        ("SNNv2_full vs MLP (0 B)", "SNNv2_full|0", "MLP|0"),
        ("SNNv2_full vs GRU (0 B)", "SNNv2_full|0", "GRU|0"),
        ("SNNv2_full vs MLP (256K)", "SNNv2_full|262144", "MLP|262144"),
        ("SNNv2_full vs GRU (256K)", "SNNv2_full|262144", "GRU|262144"),
        ("SNNv2_full vs TCN (256K)", "SNNv2_full|262144", "TCN|262144"),
    ]
    fam_r40 = apply_holm([
        (name, paired_n15_test(stress_seed_mean("raw40", a), stress_seed_mean("raw40", b)))
        for name, a, b in fam_r40_pairs
    ])

    # Family C: kwta (note: check if kwta exists in all 3 curricula or only ABCA)
    kwta_currs = [c for c in CURRICULA_3 if "kwta" in stress[(c, 0)] and stress[(c, 0)]["kwta"]]
    fam_kwta = apply_holm([
        (
            f"kwta_0.35 vs kwta_0.00 ({b} B)",
            paired_n15_test(
                [float(np.mean([stress[(c, s)]["kwta"][f"kwta_0.35|{b}"]["auroc"] for c in kwta_currs])) for s in SEEDS],
                [float(np.mean([stress[(c, s)]["kwta"][f"kwta_0.00|{b}"]["auroc"] for c in kwta_currs])) for s in SEEDS],
            ),
        )
        for b in [0, 16384, 262144]
    ])

    # Family D: sparse feedback (25% and 10% labeled frames)
    fam_sfb_pairs = []
    for p_lbl in ["0.25", "0.10"]:
        for b in [0, 16384]:
            fam_sfb_pairs.append((f"SNNv2_full vs MLP (p={p_lbl}, {b} B)", f"SNNv2_full|{p_lbl}|{b}", f"MLP|{p_lbl}|{b}"))
            fam_sfb_pairs.append((f"SNNv2_full vs GRU (p={p_lbl}, {b} B)", f"SNNv2_full|{p_lbl}|{b}", f"GRU|{p_lbl}|{b}"))
    fam_sfb = apply_holm([
        (name, paired_n15_test(stress_seed_mean("sparse_fb", a), stress_seed_mean("sparse_fb", b)))
        for name, a, b in fam_sfb_pairs
    ])

    # ------------------------------------------------------------------
    # 2. Load _pub_upgrade_cache (j76: 15x3; jx occluded: 15x2)
    # ------------------------------------------------------------------
    j76 = {
        (c, s): json.loads((PUB / f"j76_{c}_s{s}.json").read_text())
        for c in CURRICULA_3 for s in SEEDS
    }
    jx = {
        (c, s): json.loads((PUB / f"jx_{c}_s{s}.json").read_text())
        for c in CURRICULA_X for s in SEEDS
    }

    def j76_seed_mean(section: str, key: str, metric: str = "auroc") -> List[float]:
        return [
            float(np.mean([j76[(c, s)][section][key][metric] for c in CURRICULA_3]))
            for s in SEEDS
        ]

    def jx_seed_mean(key: str, metric: str = "auroc") -> List[float]:
        return [
            float(np.mean([jx[(c, s)][key][metric] for c in CURRICULA_X]))
            for s in SEEDS
        ]

    # Family E: crossover (Adam vs SGD vs STILL) — 14 key comparisons
    fam_cross_pairs = [
        ("STILL_full vs MLP_Adam (0 B)", "STILL_full|0", "MLP_Adam|0"),
        ("STILL_frz1 vs MLP_Adam (0 B)", "STILL_frz1|0", "MLP_Adam|0"),
        ("STILL_full vs MLP_SGD (0 B)", "STILL_full|0", "MLP_SGD|0"),
        ("STILL_full vs GRU_SGD (0 B)", "STILL_full|0", "GRU_SGD|0"),
        ("MLP_SGD vs MLP_Adam (0 B)", "MLP_SGD|0", "MLP_Adam|0"),
        ("STILL_full vs MLP_Adam (8 KiB)", "STILL_full|8192", "MLP_Adam|8192"),
        ("STILL_full vs MLP_Adam (16 KiB)", "STILL_full|16384", "MLP_Adam|16384"),
        ("STILL_full vs MLP_Adam (32 KiB)", "STILL_full|32768", "MLP_Adam|32768"),
        ("STILL_full vs MLP_SGD (32 KiB)", "STILL_full|32768", "MLP_SGD|32768"),
        ("STILL_full vs MLP_SGD (64 KiB)", "STILL_full|65536", "MLP_SGD|65536"),
        ("STILL_full vs MLP_Adam (64 KiB)", "STILL_full|65536", "MLP_Adam|65536"),
        ("STILL_full vs GRU_Adam (16 KiB)", "STILL_full|16384", "GRU_Adam|16384"),
        ("STILL_full vs GRU_SGD (32 KiB)", "STILL_full|32768", "GRU_SGD|32768"),
        ("STILL_full vs GRU_SGD (64 KiB)", "STILL_full|65536", "GRU_SGD|65536"),
    ]
    fam_cross = apply_holm([
        (name, paired_n15_test(j76_seed_mean("crossover", a), j76_seed_mean("crossover", b)))
        for name, a, b in fam_cross_pairs
    ])

    # Family F: Leave-One-Out ablation (0 B and 16 KiB)
    loo_keys = ["No_RMS", "No_AGMP", "No_plastic_fc1", "Plus_kWTA_35", "No_Meta", "No_OTTT_trace", "No_TMC_init"]
    fam_loo = apply_holm([
        (
            f"{k} - Full ({b} B)",
            paired_n15_test(j76_seed_mean("loo_ablation", f"{k}|{b}"), j76_seed_mean("loo_ablation", f"Full|{b}")),
        )
        for b in [0, 16384] for k in loo_keys
    ])

    # Family G: Synthetic Occluded Dynamic Intersection (15 seeds clustered over X1231, X3213)
    fam_occ_pairs = []
    for b in [0, 16384, 65536]:
        fam_occ_pairs.append((f"STILL_full vs MLP_Adam ({b} B)", f"STILL_full|{b}", f"MLP_Adam|{b}"))
        fam_occ_pairs.append((f"STILL_full vs GRU_Adam ({b} B)", f"STILL_full|{b}", f"GRU_Adam|{b}"))
        fam_occ_pairs.append((f"STILL_full vs TCN_Adam ({b} B)", f"STILL_full|{b}", f"TCN_Adam|{b}"))
    fam_occ_pairs.append(("STILL_frz1 vs MLP_Adam (0 B)", "STILL_frz1|0", "MLP_Adam|0"))
    fam_occ_pairs.append(("STILL_frz1 vs GRU_Adam (0 B)", "STILL_frz1|0", "GRU_Adam|0"))
    fam_occ_pairs.append(("STILL_frz1 vs TCN_Adam (0 B)", "STILL_frz1|0", "TCN_Adam|0"))
    fam_occ = apply_holm([
        (name, paired_n15_test(jx_seed_mean(a), jx_seed_mean(b)))
        for name, a, b in fam_occ_pairs
    ])

    # Also compute exact per-model seed-clustered means & SDs for occluded intersection
    occ_summary = {}
    all_jx_keys = sorted({k for c in CURRICULA_X for k in jx[(c, 0)].keys()})
    for k in all_jx_keys:
        present_currs = [c for c in CURRICULA_X if k in jx[(c, 0)]]
        vals = [
            float(np.mean([jx[(c, s)][k]["auroc"] for c in present_currs]))
            for s in SEEDS
        ]
        occ_summary[k] = {
            "curricula": present_currs,
            "n_seeds": 15,
            "n_runs_clustered": 15 * len(present_currs),
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
        }

    # ------------------------------------------------------------------
    # 3. Closed-loop Level-2 contact-event audit (84 stage files, 336 eps)
    # ------------------------------------------------------------------
    nav_files = sorted(glob.glob(str(L2 / "*_nav.json")))
    assert len(nav_files) == 84, f"Expected 84 stage files, found {len(nav_files)}"
    l2_audit = {"total_stage_files": len(nav_files), "total_episodes": 0, "total_tf_jumps": 0, "stages": {}}
    for fp in nav_files:
        d = json.loads(Path(fp).read_text())
        stage = d["stage"]
        lbl = d["label"]
        eps = d["episodes"]
        l2_audit["total_episodes"] += len(eps)
        l2_audit["total_tf_jumps"] += int(d.get("tf_jumps", 0))
        st = l2_audit["stages"].setdefault(stage, {}).setdefault(lbl, {
            "n_stages": 0, "n_episodes": 0, "successes": 0,
            "contact_episodes": 0, "total_contact_ticks": 0, "total_dist_m": 0.0,
            "total_cm_stop_ticks": 0, "tf_jumps": 0,
        })
        st["n_stages"] += 1
        st["n_episodes"] += len(eps)
        st["tf_jumps"] += int(d.get("tf_jumps", 0))
        for e in eps:
            st["successes"] += int(bool(e["success"]))
            c = int(e.get("collisions", 0))
            if c > 0:
                st["contact_episodes"] += 1
            st["total_contact_ticks"] += c
            st["total_dist_m"] += float(e.get("path_length_m", 0.0))
            st["total_cm_stop_ticks"] += int(e.get("cm_stop_ticks", 0))

    assert l2_audit["total_episodes"] == 336

    # Check replay_curve raw40 curriculum availability
    raw40_joint_currs = [c for c in CURRICULA_3 if "MLP_Joint|0" in stress[(c, 0)]["raw40"]]

    result = {
        "metadata": {
            "independent_units": 15,
            "min_exact_two_sided_wilcoxon_p_n15": MIN_EXACT_P_N15,
            "note": (
                "All paired Wilcoxon tests cluster curricula per seed (mean across curricula) "
                "before testing n=15 independent seed pairs using exact two-sided method. "
                "No p-value can be below 2/2^15 = 6.1035e-5."
            ),
            "kwta_curricula": kwta_currs,
            "raw40_joint_curricula": raw40_joint_currs,
            "occluded_curricula": CURRICULA_X,
            "tier1_per_seed_cache_present": False,
        },
        "replay_curve_n15": fam_rc,
        "raw40_n15": fam_r40,
        "kwta_n15": fam_kwta,
        "sparse_fb_n15": fam_sfb,
        "crossover_n15": fam_cross,
        "loo_n15": fam_loo,
        "occluded_n15": fam_occ,
        "occluded_summary_n15": occ_summary,
        "level2_contact_audit": l2_audit,
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(f"Wrote {OUT}")

    for fname in ["replay_curve_n15", "raw40_n15", "kwta_n15", "sparse_fb_n15", "crossover_n15", "loo_n15", "occluded_n15"]:
        print(f"\n=== {fname} (m={len(result[fname])}) ===")
        for k, v in result[fname].items():
            print(f"  {k:40s} d={v['mean_diff']:+.4f} [{v['ci95_lo']:+.4f},{v['ci95_hi']:+.4f}] p_raw={v['p_raw']:.4e} p_holm={v['p_holm']:.4e}")

    print("\n=== Level-2 Contact Audit ===")
    print(f"Stages: {l2_audit['total_stage_files']}, Episodes: {l2_audit['total_episodes']}, TF jumps: {l2_audit['total_tf_jumps']}")
    for st in ["A_base", "B_adapt", "C_adapt", "A_return"]:
        tot_ep = sum(v["n_episodes"] for v in l2_audit["stages"][st].values())
        tot_ce = sum(v["contact_episodes"] for v in l2_audit["stages"][st].values())
        tot_tk = sum(v["total_contact_ticks"] for v in l2_audit["stages"][st].values())
        print(f"  {st:10s} eps={tot_ep} contact_eps={tot_ce} total_contact_ticks={tot_tk}")


if __name__ == "__main__":
    main()
