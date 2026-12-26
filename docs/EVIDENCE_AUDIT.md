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
| **Statistical units & `p=1.00`** | Reported `n=45` (`15×3`) without seed-level clustering and described `p=1.00` as "statistically indistinguishable / tie". | Added **strictly independent `n=15` seed-clustered paired tests** with **95% CIs on `ΔAUROC`** (`results/final_audit_stats.json`). All `p=1.00` statements corrected to **"no statistically significant difference detected (not formal equivalence; TOST not performed)"**. |
| **Offline BPTT vs. online learning** | Noted briefly. | Stated explicitly in Abstract, Method, Table II, and Limitations: Stage-0 warm-start and offline Joint bounds use surrogate-gradient BPTT; only online `adapt_step` is `@torch.no_grad()` zero-backpropagation. |
| **Level-2 collision severity** | Highlighted `100%` `Env C` success without `col/100m` or contact-tick severity. | Extracted and reported **exact `col/100m`, `ticks/m`, contact-tick severity when hit, `near/m`, median min clearance, and collision-monitor stop ticks** from raw `results/level2_v2/*_nav.json`. |
| **v1 bumper topic audit** | Early v1 runs listened to empty `/bumper/contacts`. | Preserved full erratum in `docs/RESULTS_SUMMARY.md` Section 8; all Level-2 numbers in the manuscript come exclusively from the audited Gazebo Sim 8 `bumper_contact_bridge` (`ROS_BUMPER_HITS=745` verified). |

---

## 2. Complete Figure & Table Traceability Matrix

| Paper Element | Source File / Script | Underlying Raw JSON Output |
|---|---|---|
| **Fig. 1** (Architecture) | `scripts/generate_publication_figures.py` | Code architecture (`src/`, `still_ml/`) |
| **Fig. 2** (Gazebo Arena + Trajs) | `scripts/generate_paper_extras.py` | Gazebo screenshot + `results/level2_v2/*_nav.json` |
| **Fig. 3** (Phase Boundary + 40d) | `scripts/generate_publication_figures.py` | `results/stress_proof_summary.json` |
| **Fig. 4** (0 B vs Adam) | `scripts/generate_publication_figures.py` | `results/stress_proof_summary.json` |
| **Fig. 5** (All 14 Models) | `scripts/generate_publication_figures.py` | `results/tier1_bench_summary.json` |
| **Fig. 6** (Component Ablation) | `scripts/generate_paper_extras.py` | `results/level1_v2_summary.json` |
| **Fig. 7** (kWTA & Sparse Labels) | `scripts/generate_publication_figures.py` | `results/stress_proof_summary.json` |
| **Fig. 8** (Closed-Loop Gazebo) | `scripts/update_fig6_all7.py` | `results/level2_all7_summary.json` |
| **Fig. 9** (Reliability Diagram) | `scripts/generate_publication_figures.py` | `results/tier1_bench_summary.json` |
| **Fig. 10** (True Persistent RAM & SGD) | `scripts/generate_audit_figures.py` | `results/pub_upgrade_summary.json` |
| **Fig. 11** (LOO Ablation & Occluded) | `scripts/generate_audit_figures.py` | `results/pub_upgrade_summary.json` |
| **Fig. 12** (Separated CPU/CUDA Latency) | `scripts/generate_audit_figures.py` | `results/pub_upgrade_summary.json` |
| **Fig. 13** (Weight Drift & Update Norms) | `scripts/generate_drift_figure.py` | `results/optimizer_drift_summary.json` |
| **Table I** (Related Work) | Literature audit (verified DOIs/arXiv) | Primary papers `[2]–[14]` |
| **Table II** (Memory Breakdown) | `tests/test_pub_audit.py` + `run_pub_upgrade.py` | `results/pub_upgrade_summary.json` |
| **Table III** (Phase Boundary) | `run_stress_proof.py` + `compute_final_audit_stats.py` | `results/stress_proof_summary.json` + `final_audit_stats.json` |
| **Table IV** (Holm-Bonferroni) | `run_tier1_bench.py` + `compute_final_audit_stats.py` | `results/tier1_bench_summary.json` + `final_audit_stats.json` |
| **Table V** (Closed-Loop Gazebo) | `scripts/compute_final_audit_stats.py` + `scripts/analyze_level2_v2.py` | `results/level2_all7_summary.json` + `final_audit_stats.json` |
| **Table VI** (NeuroBench + Latency) | `run_tier1_bench.py` + `run_pub_upgrade.py` | `results/tier1_bench_summary.json` + `pub_upgrade_summary.json` |

---

## 3. Completed vs. Remaining Experiments

- **Completed & verified (all original data preserved):**
  - 14-model Tier-1 benchmark (`630` runs, `results/tier1_bench_summary.json`)
  - Replay-scarce phase boundary + raw 40-dim + kWTA + sparse feedback (`results/stress_proof_summary.json`)
  - Fine-grained `0→64 KiB` crossover (`Adam` vs `SGD` vs `STILL`), LOO ablation, synthetic occluded dynamic intersection (`n=30`), and separated CPU/CUDA latency (`results/pub_upgrade_summary.json`)
  - Weight-drift & optimizer-update dynamics (`30` jobs, `n=15` seeds, `results/optimizer_drift_summary.json`)
  - Seed-clustered `n=15` tests, paired 95% CIs on `ΔAUROC`, occluded dataset audit, and expanded Level-2 safety metrics (`results/final_audit_stats.json`)
  - Audited Level-2 Gazebo Sim 8 closed-loop benchmark: **`84/84` clean stages (`336` episodes, `n=3` seeds)** including **`B4_MLP_replay`** (`results/level2_all7_summary.json`).
- **Explicitly NOT executed (documented as future work / compute budget):**
  - Expanding all 7 controllers in live Gazebo Sim 8 from `n=3` to `n=10` seeds (requires `~6–8` additional hours of real-time simulation on this laptop).
  - Live zero-shot `Env U` Gazebo closed-loop trials and hardware Loihi 2 / SpiNNaker2 *System Track* measurements.
  - Formal equivalence testing (TOST) with pre-registered equivalence margins.
