# STILL — Final Publication Audit Report

**Final Manuscript:** [`paper/still_ieee_final.pdf`](../paper/still_ieee_final.pdf) (editable source: [`paper/still_ieee.html`](../paper/still_ieee.html))  
**Repository:** `https://github.com/Akszayan/STILL-snn`  
**Audit Standard:** Zero fabricated measurements, zero hidden ANN/SGD wins, all original experiment JSONs preserved untouched, every inferential claim backed by exact `n=15` seed-clustered raw caches.

---

## 1. Root-Cause Corrections Implemented at the Source

| Audit Finding | Root Cause | Source-Level Fix |
|---|---|---|
| **1. Legacy unclustered `n=45` tests in Table IV** | `still_ml/runners/run_tier1_bench.py` pooled 15 seeds × 3 curricula as 45 independent pairs and did not save per-seed caches. | Patched `run_tier1_bench.py` to archive every seed in `results/_tier1_cache/{curriculum}_s{seed}.json` and compute **exact two-sided seed-clustered paired Wilcoxon tests (`n=15`, `min p_raw = 2/2¹⁵ = 6.1035×10⁻⁵`)** with paired 95% t-CIs and Holm-Bonferroni (`m=9`, `min p_holm = 5.493×10⁻⁴`). Re-ran full 45-job benchmark (`1,101.6 s`, exit 0) to **`results/tier1_bench_summary_n15.json`** (original `tier1_bench_summary.json` preserved untouched). Regenerated **Fig. 7** (`fig4_comprehensive_cl_ranking.png`) and **Fig. 12** (`fig7_calibration_reliability.png`, exact `GRU_rep ECE = 0.095`, `GRU_DERpp ECE = 0.079`, `STILL = 0.044`, `MLP = 0.045`, `TCN = 0.174`). |
| **2. Figure 2 success-rate contradiction** | `scripts/generate_paper_extras.py` only plotted 6 controllers (omitting `B4_MLP_replay`), while `Fig. 2` caption claimed *"all learned predictors achieve 100.0%"* despite `B4_MLP_replay` achieving `91.7%` (11/12). | Patched `generate_paper_extras.py` to plot **all 7 controllers** (including `B4_MLP_replay`), regenerated `fig9_sim_and_trajectories.png`, and corrected Fig. 2 caption with exact `Env C` success rates (`Nav2 83.3%`, `MLP ER 91.7%`, `STILL & GRU 100.0%`). |
| **3. Pareto frontier overstated STILL** | `scripts/generate_audit_figures.py` labeled `138–203 KiB` as *"STILL Pareto Frontier"*, omitting zero-state `GRU (SGD)` and `MLP (SGD)` which dominate below `146 KiB`. | Computed the **exact non-dominated Pareto step-curve** over `(true_total_persistent_bytes, AUROC_IQM)` from `results/pub_upgrade_summary.json`, patched `generate_audit_figures.py`, regenerated `fig10_total_memory_and_sgd.png` (**Fig. 5B**), and updated captions/takeaway: **`GRU/MLP (SGD)` own `126.1–143.4 KiB` (`0.766–0.808`) → `STILL (full)` owns `146.6–186.6 KiB` (`0.815–0.860`) → `MLP (Adam)` owns `≥442.1 KiB` (`0.870` at `48 KiB` replay)**. |
| **4. Methodology & AGMP/update ambiguity** | Text compressed the exact ordering of `pre_loss`, warmup, Huber clipping, live vs. replay gain/scaling, bias updates, metaplasticity timing, and replay insertion. | Audited `still_ml/snn/still_v2.py` and `still_ml/common/novelty.py` line by line; updated **Section III-B** equations verbatim (including `state=None` pre-loss, `g_min=0.35` warmup for `t<30`, `μ_f` before scoring `z_t`, Huber-clipped variance `±3σ`, multiplicative decay `(1−10⁻⁴)`, bias bounds `[−3, 3]`, post-update `ν_ℓ` on both live & replay, post-replay insertion) and added concise **`Algorithm 1`** pseudocode box. Fixed cross-ref (`Section V-B → V-C`). |
| **5. Literature depth & verified citations** | Missing core continual-learning survey, lifelong mobile robot navigation, and neuromorphic robotics milestones. | Added **5 verified peer-reviewed citations `[16]–[20]`**: Wang *et al.* (*IEEE TPAMI* 2024), Liu, Xiao & Stone (*IEEE RA-L* 2021), Espino, Bain & Krichmar (*IEEE RA-L* 2024), Paredes-Vallés *et al.* (*Sci. Robot.* 2024), and Bellec *et al.* (*Nature Commun.* 2020), integrated into **Section II** and **Table I**. |
| **6. All remaining statistical & count audits** | Prior pass (`2ab6d7e`) had already fixed `_stress_cache`, `_pub_upgrade_cache`, occluded `n=15` vs `30` runs, sequential `Fig. 1 → Fig. 13`, and `84/84` stages / `336` episodes / `73` contact episodes (`55,366` ticks). | Re-verified zero stale `n=45` inferential p-values, zero `p < 6.10×10⁻⁵` anywhere in the entire manuscript, zero `"every ANN"` contradictions, and updated `README.md` completely to match `paper/still_ieee_final.pdf`. |

---

## 2. Verification Summary

- **Experiments rerun:** `still_ml/runners/run_tier1_bench.py --workers 10 --out results/tier1_bench_summary_n15.json` (`45` cached seed-curriculum jobs, `1,101.6 s`, exit 0; saved `results/_tier1_cache/`).
- **Exact `n=15` Table IV check (`m=9` Holm):** All 9 pairwise comparisons yield `p_raw = 6.1035×10⁻⁵`, `p_holm = 5.493×10⁻⁴` for AUROC (`ΔAUROC = +0.015` to `+0.181`, all 95% CIs strictly positive). For Brier: `7/9` significant (`p_holm ≤ 1.28×10⁻³`); `STILL vs MLP (DER++)` (`p_holm = 0.661`) and `STILL (OTTT-ER) vs STILL (DER++)` (`p_holm = 0.978`).
- **Figures regenerated:** `fig4_comprehensive_cl_ranking.png` (**Fig. 7**), `fig7_calibration_reliability.png` (**Fig. 12**), `fig9_sim_and_trajectories.png` (**Fig. 2**), `fig10_total_memory_and_sgd.png` (**Fig. 5**), plus earlier `fig1`, `fig2`, `fig3`, `fig5`, `fig6`, `fig11`, `fig13`.
- **Unit tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v tests/` → **`17/17 passed`**.
- **Original data preserved:** `results/tier1_bench_summary.json`, `results/stress_proof_summary.json`, `results/pub_upgrade_summary.json`, `results/level2_v2_summary.json`, and all raw `results/level2_v2/*_nav.json` files remain untouched.

---

## 3. Unresolved Items (Explicitly Disclosed as Limitations / Future Work)

1. **Closed-loop Gazebo seed count (`n=3` vs `n≥10`):** Expanding all 7 controllers in real-time Gazebo Sim 8 from 3 to 10 matched seeds requires `~6–8` additional hours of laptop simulation time.
2. **Unseen live `Env U` Gazebo trials:** Zero-shot holdout `Env U` is evaluated offline at Level 1 (`U-AUROC`) but not yet run in closed-loop Gazebo.
3. **Formal equivalence testing (TOST):** Non-significant comparisons (`p_holm = 1.00`, e.g., `STILL` vs `MLP Adam` across `8–32 KiB`) are reported strictly as *no statistically significant difference detected*, not proven equivalence.
4. **Neuromorphic hardware (`System Track`):** All measurements execute in software on conventional CPU/GPU hardware; 45 nm CMOS energy figures are analytical models only (`System Track: not reported`).
5. **Modality scope:** Current perception uses 2D LiDAR + wheel odometry only (no event cameras or IMUs).
