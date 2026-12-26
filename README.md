# STILL — Spike-Timed Incremental Local Learning

**Spikes, Replay, and Optimizer State: Mapping the Memory–Optimizer Phase Boundary in Continual Robot Navigation**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)
![Gazebo](https://img.shields.io/badge/Gazebo-Sim%208-F58220)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-17%2F17%20Passing-15803D)
![License](https://img.shields.io/badge/License-MIT-slate)

> **NeuroBench Track Notice:** All experiments execute in software on conventional hardware (`System Track: not reported`; no physical Loihi 2 / SpiNNaker2 / Akida power measurements). Any energy ratios cited in [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) are **Algorithm Track** analytical 45 nm CMOS models only — not measured software energy savings.  
> **Training Transparency:** Offline Stage-0 initialization and offline Joint bounds use surrogate-gradient BPTT with Temporal Model Calibration (TMC); all online continual adaptation inside STILL runs strictly with **`@torch.no_grad()` zero-backpropagation local plasticity**.

---

## Executive Finding

Does a spiking neural network with online local plasticity outperform conventional gradient-based ANNs in continual mobile robot navigation — when both paradigms receive identical inputs, targets, parameter counts, and audited byte budgets?

We evaluated **STILL** (*multi-timescale PLIF + OTTT-inspired neuron-local rate traces + per-neuron RMS scaling + per-neuron metaplasticity + AGMP-inspired loss-surprise gate*) against approximately parameter-matched **`MLP`**, **`GRU`**, and causal **`TCN`** baselines (both **Adam** and **zero-state SGD**, plus `ER`, `DER++`, `A-GEM`, and offline `Joint` bounds). All inferential tests cluster curricula per seed (**`n=15` independent seed-level units**; exact two-sided Wilcoxon lower bound `2/2¹⁵ = 6.10×10⁻⁵`, Holm-Bonferroni corrected, paired 95% t-CIs).

**There is no blanket winner — there is a sharp memory–optimizer phase boundary and a shared three-zone Pareto frontier over true persistent RAM:**

- **Persistent RAM Taxonomy:** Separates **(a) Replay Memory**, **(b) Persistent Algorithm State** (weights + activation/threshold state + Adam `m+v` or plasticity metadata), and **(c) Peak Runtime Memory** (`608.7 MiB` Python/PyTorch RSS). Counting Adam's FP32 `m+v` buffers (`2×W`: `+262.8 KiB` MLP, `+251.8 KiB` GRU), **STILL (`3,840 B` total plasticity state) uses `2.7–2.8×` less persistent algorithm state** than Adam ANNs at `0 B` replay (`138.6` vs. `377.9–394.1 KiB`).
- **Memory-Free CL (`0 B` replay):** **Zero-state SGD wins** (`MLP SGD 0.794`, `GRU SGD 0.766` vs. `STILL 0.713–0.724`, `p_holm = 8.54×10⁻⁴`, `n=15`) because adaptive scaling amplifies rehearsal-free weight drift (`1.44×` Adam, `0.95×` STILL vs. `0.05×` SGD). Against **Adam ANNs**, STILL wins (`+0.056` AUROC vs. `MLP Adam`, `p_holm = 8.54×10⁻⁴`), halves forgetting, and cuts Brier error (`0.093` vs. `0.165`).
- **Low-Replay Regime (`8–64 KiB` replay):** `SGD` flatlines (`0.805–0.812`; drift `0.05–0.08×`), while **STILL rises to `0.815–0.860`** (drift `0.65×` at `16 KiB`), beating `MLP (SGD)` by `+0.032` to `+0.037` at `32–64 KiB` (`p_holm = 8.54×10⁻⁴`, `n=15`), beating `GRU (Adam)` across `8–32 KiB` (`p_holm ≤ 2.56×10⁻³`), and showing **no statistically significant difference vs. `MLP (Adam)` across `8–32 KiB`** (`p_holm = 1.00`; formal TOST equivalence not performed) at `~258 KiB` lower persistent state.
- **Exact Non-Dominated Pareto Frontier (True Persistent RAM):** `GRU (SGD)` / `MLP (SGD)` own **`126.1–143.4 KiB`** (`0.766–0.808`), **`STILL (full)`** owns **`146.6–186.6 KiB`** (`0.815–0.860`), and **`MLP (Adam)`** owns **`≥442.1 KiB`** (`0.870` at `48 KiB` replay; `0.886` at `256 KiB`).
- **Closed-Loop Gazebo Sim 8 (`84/84` completed stages · `336` episodes · `73` contact episodes [`55,366` ticks] · `n=3` seeds):** On dynamic noisy **`Env C`**, classical Nav2 succeeds **`83.3%`** (`10/12`), **`MLP (Adam+ER)` succeeds `91.7%`** (`11/12`), and all `STILL` and `GRU` controllers reach **`100.0%`** (`12/12`; trade-off: `STILL` incurred `6/12` dynamic contact episodes vs. `5/12` for `GRU`/`MLP`/`Nav2`). On return to static **`Env A`** (`0/84` contact episodes), **only `GRU (Online FT, 0 B)` forgot** (`91.7%`, `ΔSPL -0.088`, `ΔNear +37.0/ep`); **`STILL (Local, 0 B)` retained `100.0%`** (`ΔSPL -0.008`, `ΔNear +4.7/ep`, median clearance `0.37 m`).

> **Final Publication PDF & Audit:** [paper/still_ieee_final.pdf](paper/still_ieee_final.pdf) · Final peer-review audit: [docs/FINAL_PUBLICATION_AUDIT.md](docs/FINAL_PUBLICATION_AUDIT.md) · Traceability log: [docs/EVIDENCE_AUDIT.md](docs/EVIDENCE_AUDIT.md).

---

## System Architecture

<p align="center">
  <img src="docs/figures/fig1_architecture.png" alt="STILL Comparative Architecture" width="100%">
</p>

Both branches share the exact same **TorQ-R1** differential-drive robot (`src/still_description`, primitive CAD collisions, DART 2 ms physics, 2 driven wheels `1.5 N·m`, real `DiffDrive` wheel `/odom`, `nav2_map_server` + `nav2_amcl`, exact rectangular `footprint`, bridged Gazebo Sim 8 chassis contact sensor), identical ego-observable features (`76`-dim or raw `40`-dim), identical delayed self-supervised collision-risk targets (`0.5 s / 1.0 s / 2.0 s × 12 sectors`, zero task IDs), and exact persistent-byte accounting.

---

## Key Visual Evidence (Sequential Fig. 1–13 in Manuscript)

### 1. Memory–Optimizer Phase Boundary & Exact Pareto Frontier (`n=15` Independent Seeds)
<p align="center">
  <img src="docs/figures/fig10_total_memory_and_sgd.png" alt="Persistent Memory Audit and Exact Pareto Frontier" width="100%">
</p>

### 2. Replay-Scarce Phase Boundary vs. Adam ANNs (`76`-dim & Raw `40`-dim)
<p align="center">
  <img src="docs/figures/fig2_replay_phase_boundary.png" alt="Replay Phase Boundary and Raw 40-dim Test" width="100%">
</p>

### 3. Weight-Drift & Optimizer-Update Dynamics (`n=15` Seeds, `0.00%` Clamping)
<p align="center">
  <img src="docs/figures/fig13_optimizer_drift.png" alt="Weight Drift and Optimizer Update Dynamics" width="100%">
</p>

### 4. Closed-Loop Gazebo Sim 8 + ROS 2 Jazzy (All 7 Controllers, `84` Stages, `336` Episodes, `n=3` Seeds)
<p align="center">
  <img src="docs/figures/fig6_closed_loop_gazebo.png" alt="Closed-Loop Gazebo Evaluation All 7 Controllers" width="100%">
</p>

| Metric | Nav2 MPPI | `GRU` (FT, `0 B`) | `GRU` (ER, `256K`) | `MLP` (ER, `256K`) | **STILL** (`0 B`) | **STILL** (`256K`) | **STILL** (`1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Env C` Success** (`n=12` eps) | `83.3%` | **`100.0%`** | **`100.0%`** | `91.7%` | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **`Env C` SPL** | `0.815` | **`0.981`** | `0.974` | `0.896` | `0.978` | `0.973` | `0.979` |
| **`Env C` Contact Eps (`col/100m`)** | `5/12` (`5.43`) | `5/12` (`5.16`) | `5/12` (**`5.11`**) | `5/12` (`5.65`) | `6/12` (`6.16`) | `6/12` (`6.12`) | `6/12` (`6.17`) |
| **`Env C` Severity (ticks/hit)** | `646.6` | **`561.6`** | `869.4` | `917.6` | `691.2` | `1047.3` | `830.3` |
| **`A_return` Success** (`0/12` hits) | `100.0%` | **`91.7%`** *(forgot)* | `100.0%` | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` |
| **`ΔSPL` (`A_ret − A_base`)** | `-0.010` | **`-0.088`** | **`+0.002`** | `+0.000` | `-0.008` | `-0.011` | `+0.001` |
| **`ΔNear/ep` (`A_ret − A_base`)** | `+3.0` | **`+37.0`** | **`-0.4`** | `+1.3` | `+4.7` | `+16.8` | `+4.3` |
| **Live CPU `p50 / p99` (ms)** | — | `0.91 / 1.36` | `0.72 / 1.03` | **`0.34 / 0.52`** | `2.13 / 3.94` | `2.16 / 3.99` | `1.91 / 3.95` |

---

## Repository Structure

```text
STILL-snn/
├── configs/                # Environments (A, B, C, U), curricula, model & Nav2 MPPI configs
├── docs/
│   ├── FINAL_PUBLICATION_AUDIT.md  # Final peer-review audit, fixes & unresolved items
│   ├── EVIDENCE_AUDIT.md           # Fig. 1–13 & Table I–VI traceability matrix
│   ├── RESULTS_SUMMARY.md          # Detailed tables & v1 bumper erratum
│   └── figures/                    # All 13 publication-grade figures
├── paper/
│   ├── still_ieee.html             # Editable IEEE two-column manuscript source
│   └── still_ieee_final.pdf        # Final publication-ready PDF
├── results/                # Preserved raw JSONs, caches & seed-clustered audit stats
├── scripts/                # World/map gen, exact n=15 stats, figure & Gazebo runners
├── src/                    # 100% Python ROS 2 Jazzy packages
├── still_ml/               # Core PyTorch library (STILL, MLP/GRU/TCN, replay, novelty)
├── tests/                  # Automated unit & invariant tests (17/17 passing)
├── CITATION.cff            # Citation metadata
├── LICENSE                 # MIT License
└── requirements.txt        # Pinned Python dependencies
```

---

## Reproducibility

```bash
# 1. Automated test suite (17/17 passing; disable ROS pytest autoload)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v tests/

# 2. Generate Gazebo worlds + 1:1 occupancy maps and build ROS 2 Jazzy workspace
.venv/bin/python scripts/generate_worlds.py
source /opt/ros/jazzy/setup.bash && colcon build --symlink-install

# 3. 14-model CL benchmark WITH per-seed caching & exact n=15 seed-clustered Wilcoxon
.venv/bin/python still_ml/runners/run_tier1_bench.py \
  --ep-dir results/episodes_v2 --workers 10 --out results/tier1_bench_summary_n15.json

# 4. Stress-proof phase boundary suite & publication-audit suite
.venv/bin/python still_ml/runners/run_stress_proof.py --workers 10
.venv/bin/python still_ml/runners/run_pub_upgrade.py --workers 10

# 5. Weight-drift study & exact n=15 seed-clustered stats + Level-2 contact audit
.venv/bin/python still_ml/runners/run_optimizer_drift.py
.venv/bin/python scripts/recompute_seed_clustered_stats.py
.venv/bin/python scripts/compute_final_audit_stats.py

# 6. Closed-loop Gazebo Sim 8 + ROS 2 Jazzy benchmark (all 7 controllers, 84 stages, 336 eps)
PYTHONUNBUFFERED=1 ./scripts/run_level2_v2_matrix.sh "0 1 2" 45 4
PYTHONUNBUFFERED=1 ./scripts/run_level2_mlp.sh "0 1 2" 45 4

# 7. Regenerate ALL figures (run update_fig6_all7.py AFTER generate_publication_figures.py)
.venv/bin/python scripts/generate_publication_figures.py
.venv/bin/python scripts/generate_paper_extras.py
.venv/bin/python scripts/generate_audit_figures.py
.venv/bin/python scripts/generate_drift_figure.py
.venv/bin/python scripts/update_fig6_all7.py
```

---

## Limitations & Scientific Integrity
1. **Software-only execution:** No physical neuromorphic hardware measurements (`System Track: not reported`).
2. **Offline Stage-0 BPTT disclosed:** Only online `adapt_step` is `@torch.no_grad()` zero-backpropagation local plasticity.
3. **Closed-loop sample size:** Live Gazebo covers all 7 controllers (`84` stages, `336` episodes, `73` contact episodes) at **`n=3` matched seeds**; expanding to **`n≥10` seeds** (~6–8 h compute), live zero-shot `Env U`, formal TOST equivalence testing, and neuromorphic silicon deployment remain future work.
4. **Full negative & trade-off reporting:** Zero-state `SGD` wins `0 B` replay, `MLP (Adam+ER)` wins `≥64 KiB` Level-1, and `STILL` incurs slightly more dynamic contact episodes (`6/12` vs. `5/12`) on `Env C`.

## License
Distributed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
