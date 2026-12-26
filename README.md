# STILL — Spike-Timed Incremental Local Learning

**A Comparative Study of Spiking and Conventional Neural Networks for Continual Learning in Adaptive Mobile Robot Navigation**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)
![Gazebo](https://img.shields.io/badge/Gazebo-Sim%208-F58220)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-15%2F15%20Passing-15803D)
![License](https://img.shields.io/badge/License-MIT-slate)

> **NeuroBench Track Notice:** All experiments execute in software on conventional hardware (`System Track: not reported`; no physical Loihi 2 / SpiNNaker2 / Akida power measurements). Any energy ratios cited in [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md) are **Algorithm Track** analytical models (45 nm CMOS) only.  
> **Training Transparency:** Offline Stage-0 initialization uses surrogate-gradient BPTT with Temporal Model Calibration (TMC); all online continual adaptation inside STILL runs strictly with **`@torch.no_grad()` zero-backpropagation local plasticity**.

---

## Executive Finding

Does a spiking neural network with online local plasticity actually beat conventional gradient-based ANNs at continual learning for robotics — without hand-waving or cherry-picking?

We evaluated **STILL** (*multi-timescale PLIF + OTTT neuron-local eligibility traces + per-neuron metaplasticity + soft astrocyte novelty gating + optional kWTA lateral inhibition*) against parameter- and byte-matched **`MLP`**, **`GRU`**, and causal **`TCN`** baselines across **`n=45` matched runs per point** (`15` seeds × `3` task-free curricula: `A→B→C→A`, `C→B→A→C`, `A→B→C→B→C→A`) with **`10,000` stratified bootstrap IQM CIs (`rliable`)** and **Holm-Bonferroni** family-wise error correction, plus **`288` live closed-loop Gazebo Sim 8 + ROS 2 Jazzy episodes**.

**There is a sharp, quantifiable memory–optimizer phase boundary (full audit incl. Adam `m+v` optimizer state):**

- **True Persistent RAM Audit:** Counting Adam's FP32 `m+v` moment buffers (`2×W`: `+262.8 KiB` MLP, `+251.8 KiB` GRU), **STILL (`3,840 B` plasticity state total) uses `2.7–2.8×` less persistent RAM** than Adam ANNs even at `0 B` replay (`138.6` vs. `377.9–394.1 KiB`).
- **Memory-Free Continual Learning (`0 B` replay):** **STILL defeats every Adam ANN** (`+0.059` to `+0.081` AUROC, `p_holm ≤ 1.14e-12` on raw `40`-dim; `1.95e-10` on `76`-dim), **halves forgetting**, and cuts Brier error (`0.093` vs `0.165`). Zero-state **`SGD` controls reveal an optimizer confound**: `MLP (SGD, 0.794)` and `GRU (SGD, 0.766)` beat both `Adam` and `STILL` at `0 B` because adaptive per-neuron step scaling (Adam or local RMS) amplifies drift without rehearsal.
- **Low-Replay Lifelong Regime (`8–64 KiB` replay = `150–203 KiB` total RAM for STILL):** `SGD` flatlines (`0.805–0.812`), while **STILL surges to `0.815–0.860`** — beating `MLP (SGD)` by `+0.032` to `+0.037` (`p_holm ≤ 3.11e-6`), beating `GRU` across all budgets, and **matching `MLP (Adam)` across `8–32 KiB` (`p_holm = 1.00`) with `~258 KiB` less persistent RAM**.
- **High-Replay Regime (`64–256 KiB` = `3%–12%` of stream):** `MLP (Adam, ER)` pulls ahead (`0.871–0.886` vs `0.859–0.865`, `p_holm ≤ 1.28e-4`), while STILL beats `GRU`, `DER++`, `A-GEM`, and `TCN` (`p_holm ≤ 6.11e-6`).
- **Closed-Loop Navigation (`Env C`, dynamic obstacles, `84/84` clean stages, `336` episodes):** Classical Nav2 MPPI succeeds **`83.3%`** (`SPL 0.815`); **`MLP (Adam, ER)` succeeds `91.7%`** (`SPL 0.896`, failing 1/12 episodes); **all `STILL` and `GRU` controllers reach `100.0%` (`SPL 0.973–0.981`)** (note: `STILL` incurred `6/12` dynamic contact episodes vs. `5/12` for `GRU`/`MLP`/`Nav2`). Without replay on return to `Env A`, **`GRU (Online FT)` was the only controller that forgot** (`91.7%`, `ΔSPL -0.088`, `ΔNear +37.0/ep`), whereas **STILL (Local, `0 B`) retained `100.0%` (`ΔSPL -0.008`, `ΔNear +4.7/ep`, median clearance `0.37 m`)**.

> **Publication-Ready Manuscript & Audit:** [paper/still_ieee.pdf](paper/still_ieee.pdf) (*Spikes, Replay, and Optimizer State: Mapping the Memory–Optimizer Phase Boundary in Continual Robot Navigation*) · Full traceability audit: [docs/EVIDENCE_AUDIT.md](docs/EVIDENCE_AUDIT.md).

---

## System Architecture

<p align="center">
  <img src="docs/figures/fig1_architecture.png" alt="STILL Comparative Architecture" width="100%">
</p>

Both branches share the exact same **TorQ-R1** differential-drive robot (`src/still_description`, primitive CAD collisions, DART 2 ms physics, 2 driven wheels `1.5 N·m`, real `DiffDrive` wheel `/odom`, `nav2_map_server` + `nav2_amcl`, exact rectangular `footprint`, verified live `/bumper/contacts`), identical ego-observable features (`76`-dim or raw `40`-dim), identical delayed self-supervised collision-risk targets (`0.5 s / 1.0 s / 2.0 s × 12 sectors`, zero task IDs), and exact total-byte memory accounting.

### Model Taxonomy

| Technical Name | Architecture | Online Learning Mechanism | Params | Key Role |
|---|---|---|---:|---|
| **STILL (OTTT + Meta + AGMP)** | Multi-timescale `PLIF`, `T=4`, direct input | Zero-backprop 3-layer OTTT (`1,376 B` traces) + local RMS + per-neuron metaplasticity + soft astrocyte gate | `33,937` | Proposed spiking framework |
| **STILL (Frozen-Encoder Local)** | Same as above (`fc1` frozen online) | Zero-backprop readout + `fc2` local plasticity + meta + AGMP | `33,937` | Isolates representation stability (`0 B` CL) |
| **STILL (OTTT-ER)** | Same as above | Zero-backprop 3-layer OTTT + experience replay | `33,937` | Isolates local plasticity w/o meta/AGMP |
| **STILL (OTTT + DER++)** | Same as above | Zero-backprop logit-distillation + ground-truth replay | `33,937` | Zero-backprop DER++ adaptation |
| **STILL (kWTA)** | Same + soft lateral inhibition (`0.20` / `0.35`) | Same + sparse firing bottleneck | `33,937` | Quasi-orthogonal sparse coding ablation |
| **STILL-DenseTrace** | Homogeneous LIF, `T=8`, δ-rate encoding | Dense `O(N·M)` traces (`84,672 B`) | `33,632` | High-trace-overhead spiking reference |
| **MLP (ER / DER++ / Online FT)** | `76 → 160 → 108 → 36` SiLU | Full backprop (Adam) | `33,632` | Exact-parity non-recurrent ANN baseline |
| **GRU (ER / DER++ / A-GEM / FT)** | `76 → 64 → 64 → 36` GRU | Full backprop (Adam) | `32,228` | Recurrent temporal ANN baseline |
| **TCN (Causal, ER)** | Causal 1D-Conv (`k=3, w=5`) | Full backprop (Adam) | `29,348` | Convolutional temporal ANN baseline |
| **Joint Upper Bounds** | Interleaved offline (`A+B+C` mixed) | Offline surrogate-gradient BPTT / Adam | `32k–34k` | Reference non-continual ceiling |

---

## Key Experimental Proofs & Visual Evidence

### 1. Replay-Scarce Phase Boundary & Raw-Stream Temporal Test (`n=45` runs/point)

<p align="center">
  <img src="docs/figures/fig2_replay_phase_boundary.png" alt="Replay Phase Boundary and Raw 40-dim Test" width="100%">
</p>

| Replay Ceiling (% of Stream) | `MLP` (IQM / Brier / `Δ1st`) | `GRU` (IQM / Brier / `Δ1st`) | **STILL (3-Layer Local)** | **STILL (Frozen-Enc Local)** | `p_holm` (vs `MLP` / vs `GRU`) |
|---:|---|---|---|---|---|
| **`0 B` (`0.0%`)** | `0.684` / `0.1653` / `-0.155` | `0.667` / `0.1289` / `-0.111` | **`0.713`** / **`0.1028`** / **`-0.086`** | **`0.724`** / **`0.0930`** / **`-0.076`** | **`1.95e-10`** / **`3.20e-7`** |
| `4 KiB` (`0.2%`) | `0.763` / `0.0953` / `-0.066` | `0.746` / `0.0926` / `-0.030` | `0.755` / **`0.0927`** / `-0.055` | `0.745` / `0.0929` / `-0.054` | `1.00` / `1.00` |
| `8 KiB` (`0.4%`) | `0.810` / `0.0890` / `-0.034` | `0.778` / `0.0891` / `-0.027` | **`0.815`** / **`0.0862`** / `-0.031` | `0.792` / **`0.0841`** / **`-0.023`** | `1.00` / **`1.61e-7`** |
| `16 KiB` (`0.7%`) | `0.829` / `0.0838` / `-0.016` | `0.794` / `0.0858` / `-0.024` | **`0.833`** / **`0.0813`** / `-0.027` | `0.803` / **`0.0803`** / `-0.021` | `1.00` / **`4.56e-7`** |
| `32 KiB` (`1.5%`) | **`0.853`** / `0.0798` / `+0.010` | `0.804` / `0.0854` / `-0.005` | `0.852` / **`0.0787`** / `-0.005` | `0.811` / `0.0790` / `-0.011` | `1.00` / **`1.59e-12`** |
| `64 KiB` (`3.0%`) | **`0.871`** / **`0.0756`** / `+0.018` | `0.820` / `0.0828` / `-0.006` | `0.859` / `0.0778` / `-0.003` | `0.818` / `0.0777` / `-0.015` | `1.28e-4` (`MLP`) / **`4.60e-12`** |
| `256 KiB` (`12%`) | **`0.886`** / **`0.0712`** / `+0.023` | `0.837` / `0.0821` / `+0.004` | `0.865` / `0.0752` / `+0.000` | `0.824` / `0.0762` / `-0.010` | `5.08e-9` (`MLP`) / **`8.13e-11`** |

*(Raw `40`-dim input without `ΔLiDAR`, `0 B` replay: **STILL (Frozen-Enc)** **`0.731`** vs `MLP 0.676` [`p_holm = 1.14e-12`], `GRU 0.676` [`3.30e-10`], `TCN 0.678` [`3.75e-7`]. Note that offline `MLP Joint (40d)` still hits `0.903`, indicating our proximity risk targets are strongly spatial/Markovian — STILL's decisive edge arises from local-plasticity stability under memory scarcity.)*

---

### 2. Memory-Free Continual Learning Proof (`0 B` Replay, `n=45`)

<p align="center">
  <img src="docs/figures/fig3_zero_replay_proof.png" alt="Zero Replay Continual Learning Proof" width="100%">
</p>

At `0 B` replay, **STILL** wins on accuracy (`0.724` vs `0.684` / `0.667`), cuts first-environment forgetting in half (`-0.076` vs `-0.155`), slashes Brier calibration error (`0.093` vs `0.165`), and generalizes better to unseen `Env U` (`0.526` vs `0.455`).

---

### 3. Comprehensive 14-Model Continual-Learning Ranking (`rliable` IQM + Brier)

<p align="center">
  <img src="docs/figures/fig4_comprehensive_cl_ranking.png" alt="Comprehensive 14-Model CL Ranking" width="100%">
</p>

Full Holm-Bonferroni tables (`n=45` matched runs), *NeuroBench* Static + Workload metrics, and measured single-thread CPU runtime profiles (`MLP 0.022 ms`, `GRU 0.055 ms`, `TCN 0.140 ms`, `STILL T=4 0.445 ms`) are documented in [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md). Note that logit-distillation **`DER++`** over-anchored under `A→B/C` distribution shifts (`GRU: 0.844 → 0.812`, `MLP: 0.885 → 0.828`) and task-free **`A-GEM`** collapsed (`0.719`).

---

### 4. Mechanistic Ablations — Soft `kWTA` Sparsity & Sparse Delayed Supervision

<p align="center">
  <img src="docs/figures/fig5_sparsity_and_supervision.png" alt="kWTA Sparsity and Sparse Supervision Ablations" width="100%">
</p>

- **Soft `kWTA` (`0 B` replay, `ABCA`, `n=15`):** Increasing lateral inhibition boosts stability from `0.716 [0.710, 0.723]` (dense) → **`0.733 [0.728, 0.737]`** (`kWTA 0.35`, non-overlapping 95% CIs). With ample replay (`256 KiB`), dense capacity wins (`0.849` vs `0.815`).
- **Sparse supervision (`76`-dim, `n=45`):** At `0 B` with only `25%`/`10%` labeled frames, STILL (`0.786` / `0.791`) stays ahead of `MLP` (`0.760` / `0.780`) and `GRU` (`0.731` / `0.742`). At `16 KiB` / `10%` labels, STILL (`0.811`) outperforms `GRU` (`0.780`, `p_holm = 7.93e-9`).

---

### 5. Closed-Loop Robotics Benchmark — Gazebo Sim 8 + ROS 2 Jazzy (`288` Episodes)

<p align="center">
  <img src="docs/figures/fig6_closed_loop_gazebo.png" alt="Closed-Loop Gazebo Evaluation" width="100%">
</p>

| Metric | Classical Nav2 MPPI | `GRU` (Online FT, `0 B`) | `GRU` (ER, `256 KiB`) | **STILL** (Local, `0 B`) | **STILL** (Local+ER, `256 KiB`) | **STILL** (Local+ER, `1 MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Env C` Success** | `83.3%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **`Env C` SPL** | `0.815` | **`0.981`** | `0.974` | `0.978` | `0.973` | `0.979` |
| **`A_return` Success** | `100.0%` | **`91.7%`** *(forgot)* | `100.0%` | **`100.0%`** | `100.0%` | `100.0%` |
| **`ΔSPL` (`A_ret − A_base`)** | `-0.010` | **`-0.088`** | **`+0.002`** | `-0.008` | `-0.011` | `+0.001` |
| **`ΔNear/Ep` (`A_ret − A_base`)** | `+3.0` | **`+37.0`** | **`-0.4`** | `+4.7` | `+16.8` | `+4.3` |
| **Live CPU `p50 / p99` (ms)** | — | `0.91 / 1.36` | **`0.72 / 1.03`** | `2.13 / 3.94` | `2.16 / 3.99` | `1.91 / 3.95` |

All learned controllers fit comfortably inside Nav2's `10 Hz` (`100 ms`) loop budget. Sample closed-loop trajectories are archived at [results/level2_v2_trajectories.png](results/level2_v2_trajectories.png).

---

### 6. Probability Calibration Reliability

<p align="center">
  <img src="docs/figures/fig7_calibration_reliability.png" alt="Calibration Reliability Diagram" width="76%">
</p>

STILL maintains tighter probability calibration (`ECE = 0.039–0.044`) than `GRU (ER)` (`0.067`), `GRU (DER++)` (`0.071`), and `TCN (ER)` (`0.174`), matching `MLP (ER)` (`0.045`).

---

## Repository Structure

```text
STILL-snn/
├── configs/                # Environments (A, B, C, U), curricula, model & Nav2 MPPI configs
├── docs/
│   ├── RESULTS_SUMMARY.md  # Full tables, Holm-Bonferroni stats, errata & NeuroBench checklist
│   └── figures/            # Unified publication-grade figures (fig1–fig7)
├── results/                # Verified JSON summaries & raw experimental plots
├── scripts/                # World/map generator, figure generator, Gazebo matrix & analyzers
├── src/                    # 100% Python ROS 2 Jazzy packages (description, sim, perception, bridge, bringup)
├── still_ml/               # Core PyTorch library (STILL SNN, MLP/GRU/TCN baselines, replay, novelty, stats)
├── tests/                  # Automated unit & invariant tests (15/15 passing)
├── CITATION.cff            # Citation metadata
├── LICENSE                 # MIT License
└── requirements.txt        # Pinned Python dependencies
```

---

## Reproducibility

```bash
# 1. Automated test suite (15/15 passing)
PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v

# 2. Generate Gazebo worlds + 1:1 occupancy maps and build ROS 2 Jazzy workspace
.venv/bin/python scripts/generate_worlds.py
source /opt/ros/jazzy/setup.bash && colcon build --symlink-install

# 3. Comprehensive 14-model continual-learning benchmark (n=15 seeds × 3 curricula)
PYTHONPATH= .venv/bin/python still_ml/runners/run_tier1_bench.py \
  --ep-dir results/episodes_v2 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --workers 10

# 4. Stress-proof phase boundary suite (0 B → 256 KiB, raw 40d, kWTA, sparse feedback)
PYTHONPATH= .venv/bin/python still_ml/runners/run_stress_proof.py \
  --ep-dir results/episodes_v2 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --workers 10

# 5. Closed-loop Gazebo Sim 8 + ROS 2 Jazzy benchmark (288 episodes)
PYTHONUNBUFFERED=1 ./scripts/run_level2_v2_matrix.sh "0 1 2" 45 4
PYTHONPATH= .venv/bin/python scripts/analyze_level2_v2.py

# 6. Regenerate all 7 publication figures in docs/figures/
.venv/bin/python scripts/generate_publication_figures.py
```

---

## Scientific Integrity & Limitations
1. **Software-only execution:** No physical neuromorphic hardware measurements (`System Track: not reported`).
2. **Offline Stage-0 initialization disclosed:** Offline warm-start uses surrogate-gradient BPTT; online continual learning uses zero-backpropagation local plasticity exclusively.
3. **Complete reporting:** Strong feedforward (`MLP`) baselines, high-replay regimes where `MLP` leads, and our earlier `/bumper/contacts` topic audit erratum are all transparently documented in [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).
4. **Future work:** Deploying `MLP (ER)` and live unseen `Env U` inside closed-loop Gazebo, expanding Level-2 seeds (`n ≥ 10`), and neuromorphic hardware deployment (Loihi 2 / SpiNNaker2).

## License
Distributed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
