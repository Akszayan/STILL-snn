# STILL — Formal Evidence Audit & Modification Log

This document provides complete traceability between every claim, table, and figure in the IEEE manuscript ([paper/still_ieee.pdf](../paper/still_ieee.pdf)) and its exact underlying script, raw data output, and statistical test.

---

## 1. Critical Corrections Applied in Final Publication Audit

| Issue Identified | Previous Wording / Behavior | Corrected Wording / Implementation |
|---|---|---|
| **0 B replay ANN claim** | Abstract/Intro stated STILL "beats every ANN" at 0 B replay. | Corrected throughout: **zero-state SGD (`MLP SGD 0.794`, `GRU SGD 0.766`) outperforms STILL (`0.713–0.724`) and Adam (`0.667–0.687`) at 0 B replay.** STILL beats **Adam ANNs** at 0 B (`p_holm=8.54e-4`, `n=15` seeds) and beats **SGD** once `≥8–64 KiB` replay is present. |
| **Memory taxonomy** | Conflated replay buffer size with total RAM and omitted Adam `m+v` buffers (`2×W`). | Explicitly separated into: **(a) Replay Memory**, **(b) Persistent Algorithm State** (weights + activation/threshold state + optimizer `m+v` or plasticity metadata), and **(c) Peak Runtime Memory** (`608.7 MiB` Python/PyTorch RSS). |
| **AGMP terminology** | Referred to the loss-surprise gate simply as "AGMP". | Corrected to **"AGMP-inspired loss-surprise gate"** (dual-timescale EMA of scalar pre-update loss, not Dong & He's exact biological tripartite-synapse spike-activity variable). |
| **OTTT terminology** | Could be read as exact per-timestep Xiao et al. OTTT. | Explicitly documented as an **OTTT-inspired time-averaged neuron-local rate-trace approximation** (`λ=0.45` live only; instantaneous batch mean `s̄_ℓ` on replay batches). |
| **Statistical units & `p=1.00`** | Reported `n=45` (`15×3`) without seed-level clustering (producing impossible exact `n=15` p-values below `6.10e-5`) and described `p=1.00` as "statistically indistinguishable / tie". | Recomputed ALL families with archived per-seed caches (`_stress_cache`, `_pub_upgrade_cache`, `level2_v2`) using **exact two-sided seed-clustered paired Wilcoxon tests (`n=15`, min `p = 2/2^15 = 6.1035e-5`)** + Holm-Bonferroni + 95% paired t-CIs (`results/seed_clustered_audit_stats.json`). Explicitly disclosed Table IV (`tier1_bench_summary.json`) as **legacy unclustered `n=45`** because per-seed caches were not archived. All `p=1.00` statements state *"no statistically significant difference detected (not formal equivalence; TOST not performed)"*. |
| **Synthetic occlusion `n=15` vs `n=30`** | Abstract wrote `n=15 seeds` while Results & caption wrote `n=30` without explaining clustering. | Reconciled everywhere: **`n=15` independent seeds × 2 curricula (`X1231`, `X3213`) = 30 clustered online runs**; order-independent offline Joint upper bounds run once per seed (`n=15` on `X1231`). Exact `n=15` `p_holm` updated (`GRU/TCN: p_holm <= 0.027`, not `4.53e-3`). |
| **Offline BPTT vs. online learning** | Noted briefly. | Stated explicitly in Abstract, Method, Table II, and Limitations: Stage-0 warm-start and offline Joint bounds use surrogate-gradient BPTT; only online `adapt_step` is `@torch.no_grad()` zero-backpropagation. |
| **Level-2 reporting & contact events** | Highlighted `100%` `Env C` success without distinguishing stages, episodes, contact episodes, and contact ticks. | Explicitly reported **`84/84` completed stages · `336` total episodes · `73` episodes with physical contact (`0` on `A_base`, `35` on `B_adapt`, `38` on `C_adapt`, `0` on `A_return`; `55,366` total contact-sensor ticks)** plus `col/100m`, contact-tick severity, `near/m`, median clearance, stop ticks, and `n=3` seed limitation (`n>=10` remaining work). |
| **Figure numbering & future work** | Figures appeared out of order (`Fig. 10`, `Fig. 13` before `Fig. 5`) and Future Work still listed `MLP+ER` closed-loop Gazebo as undone. | Renumbered strictly sequentially **`Fig. 1 → Fig. 13`** matching order of appearance across text, captions, and PNG annotations; removed outdated `MLP+ER` future-work claim and added `recompute_seed_clustered_stats.py`. |
| **v1 bumper topic audit** | Early v1 runs listened to empty `/bumper/contacts`. | Preserved full erratum in `docs/RESULTS_SUMMARY.md` Section 8; all Level-2 numbers in the manuscript come exclusively from the audited Gazebo Sim 8 chassis contact sensor bridged to `/bumper/contacts` (`ROS_BUMPER_HITS=745` verified). |

---

## 2. Complete Figure & Table Traceability Matrix (Sequential Fig. 1–13)

| Paper Element | File / Source Script | Underlying Raw JSON Output |
|---|---|---|
| **Fig. 1** (Architecture) | `fig1_architecture.png` / `scripts/generate_publication_figures.py` | Code architecture (`src/`, `still_ml/`) |
| **Fig. 2** (Gazebo Arena + Trajs) | `fig9_sim_and_trajectories.png` / `scripts/generate_paper_extras.py` | Gazebo screenshot + `results/level2_v2/*_nav.json` |
| **Fig. 3** (Phase Boundary + 40d) | `fig2_replay_phase_boundary.png` / `scripts/generate_publication_figures.py` | `results/stress_proof_summary.json` + `seed_clustered_audit_stats.json` |
| **Fig. 4** (0 B vs Adam) | `fig3_zero_replay_proof.png` / `scripts/generate_publication_figures.py` | `results/stress_proof_summary.json` + `seed_clustered_audit_stats.json` |
| **Fig. 5** (True Persistent RAM & SGD) | `fig10_total_memory_and_sgd.png` / `scripts/generate_audit_figures.py` | `results/pub_upgrade_summary.json` + `seed_clustered_audit_stats.json` |
| **Fig. 6** (Weight Drift & Update Norms) | `fig13_optimizer_drift.png` / `scripts/generate_drift_figure.py` | `results/optimizer_drift_summary.json` |
| **Fig. 7** (All 14 Models) | `fig4_comprehensive_cl_ranking.png` / `scripts/generate_publication_figures.py` | `results/tier1_bench_summary_n15.json` |
| **Fig. 8** (Component Ablation) | `fig8_component_ablation.png` / `scripts/generate_paper_extras.py` | `results/level1_v2_summary.json` |
| **Fig. 9** (kWTA & Sparse Labels) | `fig5_sparsity_and_supervision.png` / `scripts/generate_publication_figures.py` | `results/stress_proof_summary.json` + `seed_clustered_audit_stats.json` |
| **Fig. 10** (LOO Ablation & Occluded) | `fig11_loo_and_occluded.png` / `scripts/generate_audit_figures.py` | `results/pub_upgrade_summary.json` + `seed_clustered_audit_stats.json` |
| **Fig. 11** (Closed-Loop Gazebo, 7 ctrls) | `fig6_closed_loop_gazebo.png` / `scripts/update_fig6_all7.py` | `results/level2_all7_summary.json` + `seed_clustered_audit_stats.json` |
| **Fig. 12** (Reliability Diagram) | `fig7_calibration_reliability.png` / `scripts/generate_publication_figures.py` | `results/tier1_bench_summary_n15.json` |
| **Fig. 13** (Separated CPU/CUDA Latency) | `fig12_separated_latency.png` / `scripts/generate_audit_figures.py` | `results/pub_upgrade_summary.json` |
| **Table I** (Related Work) | Literature audit (verified DOIs/arXiv) | Primary papers `[2]–[14]` |
| **Table II** (Memory Breakdown) | `tests/test_pub_audit.py` + `run_pub_upgrade.py` | `results/pub_upgrade_summary.json` |
| **Table III** (Phase Boundary) | `scripts/recompute_seed_clustered_stats.py` | `results/stress_proof_summary.json` + `seed_clustered_audit_stats.json` |
| **Table IV** (14-Model Exact `n=15`) | `still_ml/runners/run_tier1_bench.py` (`results/_tier1_cache/`) | `results/tier1_bench_summary_n15.json` *(original `tier1_bench_summary.json` preserved untouched)* |
| **Table V** (Closed-Loop Gazebo) | `scripts/compute_final_audit_stats.py` + `recompute_seed_clustered_stats.py` | `results/level2_all7_summary.json` + `seed_clustered_audit_stats.json` |
| **Table VI** (NeuroBench + Latency) | `run_tier1_bench.py` + `run_pub_upgrade.py` | `results/tier1_bench_summary.json` + `pub_upgrade_summary.json` |

---

## 3. Completed vs. Remaining Experiments

- **Completed & verified (all original data preserved):**
  - 14-model Tier-1 benchmark (`630` runs, `results/tier1_bench_summary.json` — *note: per-seed raw JSON cache not archived*)
  - Replay-scarce phase boundary + raw 40-dim + kWTA + sparse feedback (`results/stress_proof_summary.json`, raw `_stress_cache/` archived)
  - Fine-grained `0→64 KiB` crossover (`Adam` vs `SGD` vs `STILL`), LOO ablation, synthetic occluded dynamic intersection (`n=15` seeds, 30 clustered online runs; Joint `n=15`), and separated CPU/CUDA latency (`results/pub_upgrade_summary.json`, raw `_pub_upgrade_cache/` archived)
  - Weight-drift & optimizer-update dynamics (`30` jobs, `n=15` seeds, `results/optimizer_drift_summary.json`)
  - Exact `n=15` seed-clustered Wilcoxon recomputation across every archived raw per-seed family + full Level-2 contact-event audit (`results/seed_clustered_audit_stats.json`)
  - Audited Level-2 Gazebo Sim 8 closed-loop benchmark: **`84/84` completed stages · `336` total episodes · `73` contact episodes (`55,366` contact-sensor ticks) · `n=3` seeds** including **`B4_MLP_replay`** (`results/level2_all7_summary.json`).
- **Explicitly NOT executed (documented as future work / remaining items):**
  - Expanding all 7 controllers (including already-implemented `B4_MLP_replay`) in live Gazebo Sim 8 from `n=3` to `n>=10` seeds (`~6–8` additional hours of real-time simulation).
  - Re-running `run_tier1_bench.py` with per-seed caching to replace Table IV's legacy unclustered `n=45` `p_holm` values with exact `n=15` seed-clustered tests.
  - Live zero-shot `Env U` Gazebo closed-loop trials and hardware Loihi 2 / SpiNNaker2 *System Track* measurements.
  - Formal equivalence testing (TOST) with pre-registered equivalence margins.
