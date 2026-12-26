# STILL — Complete Experimental Results & Reproducibility Report

**Project:** STILL (*Spike-Timed Incremental Local Learning*)  
**Repository:** `STILL-snn` (`https://github.com/Akszayan/STILL-snn`)  
**Scope:** Software-only comparative study of Spiking Neural Networks (multi-timescale PLIF + OTTT neuron-local plasticity) vs. Conventional Neural Networks (MLP, GRU, TCN + Adam/ER/DER++/A-GEM) for continual learning in adaptive mobile robot navigation.

> **Technical Nomenclature Key (mapping public names in `README.md` & `docs/figures/` to raw JSON keys below):**  
> - **STILL (OTTT + Meta + AGMP):** `SNNv2_full_*` / `V2_full_*` — multi-timescale PLIF (`T=4`, direct input), `1,376 B` OTTT traces, 3-layer zero-backprop local plasticity, per-neuron RMS + metaplasticity + soft astrocyte gate  
> - **STILL (Frozen-Encoder Local):** `SNNv2_frozen_fc1` — same with `fc1` frozen online  
> - **STILL (OTTT-ER):** `SNNv2_fc1_256k` — 3-layer local OTTT + experience replay without metaplasticity/AGMP  
> - **STILL (OTTT + DER++):** `SNNv2_DERpp_256k` — zero-backprop logit-distillation + ground-truth replay  
> - **STILL-DenseTrace (`T=8`, δ-Rate):** `SNNv1_*` — earlier homogeneous-LIF baseline with `84,672 B` dense `O(N·M)` traces  
> - **MLP / GRU / TCN Baselines:** `MLP_*`, `GRU_*`, `TCN_*`, `B1_Nav2` (classical Nav2 MPPI), `B3_GRU_no_replay` (`GRU Online FT, 0 B`), `B4_GRU_replay` (`GRU ER, 256 KiB`)

> **NeuroBench System Track Disclosure:**  
> `System Track: not reported (software-only, no physical neuromorphic hardware measured).`  
> All energy figures below are **Modeled (Algorithm Track)** using Mark Horowitz's ISSCC 2014 (45 nm, 0.9 V) reference constants as *relative architectural ratios only*, not measured 2026 physical hardware power.

---

## 1. Platform, Environment & Fairness Setup

| Component | Verified Configuration |
|---|---|
| OS / CPU / GPU | Ubuntu 24.04.5 LTS, Intel i7-13650HX (14c/20t), RTX 4060 Laptop (8 GiB VRAM) |
| Robotics Stack | ROS 2 Jazzy + Gazebo Sim 8.15.0 + Nav2 1.3.14 (`MPPIController`, `collision_monitor`) |
| Language & Architecture | **100% Python-first** (0 custom C++ plugins; built-in Nav2 `StaticLayer` + `/speed_limit`) |
| ML Runtime (isolated `.venv`) | `torch==2.11.0+cu128` (hardlinked from shared `~/.venvs/torch-cuda`), `snntorch==1.0.0`, `scikit-learn==1.10.0` |
| System Python (ROS 2) | Clean apt `rclpy` + `numpy 1.26.4` (isolated via stdlib Unix-domain socket IPC) |
| Robot Model | Adapted `TorQ-R1` (`src/still_description`, original repo untouched), cameras OFF by default, `gpu_lidar` (720 rays, 20 Hz), physics `contact` bumper |
| Shared Input/Target Contract | `x_t` (76 dims: 36 min-pooled LiDAR proximity + 36 Δproximity + `v, w, sin(θ_g), cos(θ_g)`) → `y_t` (36 dims: 12 sectors × 3 horizons `[0.5s, 1.0s, 2.0s]`) |
| Online Label Discipline | **Delayed self-supervised ego-observable targets** (`DelayedOutcomeBuffer`), **zero** simulator oracle obstacle poses, **zero** task IDs or boundary resets |
| Model Capacity Parity | GRU: **`32,228` params** vs. STILL SNN: **`33,632` params** (+4.4%) |
| Strict Total-Byte Ceiling | **`≤ 391,000 B`** across weights + states + traces/metadata + replay (SNN pays for its `84,704 B` eligibility traces out of replay: `169,280 B` replay vs. GRU's `261,740 B`) |

### Collected Shared Gazebo UI Streams (`results/episodes/`, ~1.1 MB total)
| Env | Description | Samples | Pos. Rate | Per-Horizon `[0.5, 1.0, 2.0s]` | Collisions |
|---|---|---:|---:|---|---:|
| **`A`** | Static nominal clutter, clean LiDAR | 1,431 | 0.154 | `[0.147, 0.152, 0.163]` | 0 |
| **`B`** | 3 scripted dynamic movers (`gz.transport13`), light noise | 1,430 | 0.193 | `[0.173, 0.188, 0.217]` | 0 |
| **`C`** | 6 dynamic movers + Gaussian noise (0.04m) + sector dropouts | 761 | 0.070 | `[0.051, 0.065, 0.094]` | 0 |
| **`U`** | Unseen holdout layout + 3 movers | 1,264 | 0.241 | — | 0 |

---

## 2. Level-1 Initial 10-Model Sweep (3 seeds `[0, 1, 2]`, Replay = 256 KiB, `pos_weight=6.93`)
*Full data:* `results/level1_compare_summary.json`, `results/level1_compare_curves.png`, `results/level1_compare_bars.png`.

Key initial findings (before tightening total-byte equality):
- **Task-order asymmetry flips the winner:** On `ABCA`, gradient-free local 3-factor SNN + replay (`B7`) beat `B4_GRU_replay` on AUROC (`0.861 ± 0.005` vs `0.842 ± 0.023`, `BWT = +0.0060`), and without replay (`B6`) forgot half as much as online Adam GRU (`B3`: `BWT -0.0405` vs `-0.0830`). On reversed noisy-first `CBAC`, `B4_GRU_replay` led (`0.806 ± 0.010`, `Brier 0.0965` vs `B7`'s `0.760` / `0.1446`).
- **Online task-free EWC collapsed:** `B4e_GRU_ewc` scored `AUROC-AA = 0.499 ± 0.095` on `ABCA`.
- **Two methodological issues spotted & fixed in Phase 6:** (a) SNN eligibility traces added `84,672 B` (`483 KiB` vs `391 KiB`), and (b) `B8` bundled homeostasis + novelty gating together.

---

## 3. Level-1 Strict Total-Byte-Matched Ablation (5 seeds `[0..4]`, `≤391,000 B` Total)
*Full data:* `results/phase6_ablation_summary.json`, `results/phase6_ablation_plot.png`.

### `ABCA` (`A → B → C → A`, Easy → Hard → Easy)
| Model | Total B | Replay B | AUROC-AA ↑ | Brier-AA ↓ | BWT (Brier) | Ret. Brier ↓ | Sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B4_GRU_replay` | 390,908 | 261,740 | `0.841 ± 0.021` | **`0.0561`** | `-0.0075` | **`0.0004`** | `0.000` |
| `B4g_GRU_gated` | 390,940 | 261,740 | `0.860 ± 0.006` | `0.0872` | `-0.0184` | `0.0011` | `0.000` |
| `B7_SNN_rep_only` | 390,624 | 169,280 | `0.861 ± 0.005` | `0.0634` | `+0.0038` | `0.0021` | `0.664` |
| **`B8a_SNN_gate_only`** | 390,656 | 169,280 | **`0.863 ± 0.004`** | `0.0988` | **`+0.0213`** | `0.0165` | `0.666` |
| `B8b_SNN_homeo_only` | 390,624 | 169,280 | `0.842 ± 0.007` | `0.1013` | `-0.0106` | `0.0132` | **`0.783`** |
| `B8_STILL_loss` | 390,656 | 169,280 | `0.852 ± 0.004` | `0.1512` | `-0.0394` | `0.0537` | **`0.786`** |
| `B8s_STILL_spk` | 390,656 | 169,280 | `0.854 ± 0.004` | `0.1176` | `-0.0339` | `0.0340` | **`0.786`** |

### `CBAC` (`C → B → A → C`, Reversed — Noisy First)
| Model | Total B | Replay B | AUROC-AA ↑ | Brier-AA ↓ | BWT (Brier) | Ret. Brier ↓ | Sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`B4_GRU_replay`** | 390,908 | 261,740 | **`0.793 ± 0.007`** | **`0.1109`** | **`-0.0494`** | `0.1509` | `0.000` |
| `B4g_GRU_gated` | 390,940 | 261,740 | `0.737 ± 0.013` | `0.3446` | `-0.1362` | `0.3149` | `0.000` |
| `B7_SNN_rep_only` | 390,624 | 169,280 | `0.770 ± 0.007` | `0.1441` | `-0.0945` | **`0.1065`** | `0.680` |
| `B8a_SNN_gate_only` | 390,656 | 169,280 | `0.759 ± 0.006` | `0.1750` | `-0.0833` | `0.1597` | `0.682` |
| `B8b_SNN_homeo_only` | 390,624 | 169,280 | `0.748 ± 0.009` | `0.1639` | `-0.0902` | `0.1446` | **`0.799`** |
| `B8_STILL_loss` | 390,656 | 169,280 | `0.774 ± 0.004` | `0.1992` | `-0.0676` | `0.2138` | **`0.802`** |
| `B8s_STILL_spk` | 390,656 | 169,280 | `0.769 ± 0.010` | `0.1926` | `-0.0697` | `0.1955` | **`0.802`** |

**Paired Wilcoxon Signed-Rank Tests vs. `B4_GRU_replay` (`n=5` seeds, min possible `p = 0.0625`):**
- `ABCA` AUROC: `B7` (`+0.0195`, `p=0.1875`), `B8a` (`+0.0217`, `p=0.1875`) — **statistical parity** despite 35% less replay!
- `ABCA` Brier: `B8a` (`+0.0428`, `p=0.0625`), `B8` (`+0.0952`, `p=0.0625`) — gating/homeostasis shifts probability calibration upward.
- `CBAC` AUROC: `B4_GRU_replay` leads across all 5 seeds (`B7`: `-0.0236`, `p=0.0625`; `B8`: `-0.0186`, `p=0.0625`).
- **Component isolation:** Homeostasis (`B8b`) drove the sparsity jump (`0.664 → 0.783`, cutting active SOPs ~37%), while novelty gating alone (`B8a`) delivered the highest `ABCA` AUROC (`0.863`) and BWT (`+0.0213`).

---

## 4. Modeled Energy Accounting (Algorithm Track — Horowitz ISSCC 2014, 45 nm, 0.9 V)
Constants used: `INT8 MAC = 0.23 pJ`, `FP32 MAC = 4.60 pJ`, `INT32 AC = 0.10 pJ`, `64-bit 1 MB SRAM read = 100 pJ`, `SRAM leakage = 100 mW/MB`. Excludes membrane-leak updates, router traffic, and online trace R/W (so actual hardware energy is higher).

| Configuration (Single-Sample Inference) | `ABCA` Dynamic (µJ) | `CBAC` Dynamic (µJ) | vs. INT8 GRU |
|---|---:|---:|---|
| GRU FP32 (1 MB SRAM, 31,744 MACs) | `1.757` | `1.757` | `4.3× worse` |
| **GRU INT8 (1 MB SRAM, 31,744 MACs)** | **`0.410`** | **`0.410`** | **`1.0× (baseline)`** |
| SNN `T=8` packed (1 MB SRAM, `78.6–80.0%` sparse) | `0.718` | `0.671` | **`1.6–1.8× worse`** *(2.5× better than FP32!)* |
| SNN `T=8` unpacked (1 MB SRAM) | `5.707` | `5.328` | **`13–14× worse`** |
| Static SRAM leakage (`1 ms`, ~32 kB active) | `3.223` | `3.223` | Dominates dynamic energy of both! |

*System Track:* `not reported (software-only, no physical neuromorphic hardware measured)`.

---

## 5. Level-2 Closed-Loop Nav2 MPPI Evaluation (Gazebo UI, All `tf_jumps = 0`, `collisions = 0`)
*Single-seed (`seed=0`) closed-loop pilot across 4 goals per environment; `n=5` seeds recommended before journal submission.*

### Phase 6 Uncalibrated (`pos_weight=6.93`, `max_cost=95`, `min_speed=35%`, 18s timer)
*Chart:* `results/phase6_level2_envB.png`. Over-confident risk predictions stalled all three learned models (`0%` success, `286–344` near-misses) vs. classical `B1_Nav2` (`25%` success, `63` near-misses) — proving Level-1 AUROC does not guarantee Level-2 navigation gains.

### Phase 7 Calibrated (`pos_weight=1.5`, `prob_floor=0.25`, `max_cost=65`, `min_speed=55%`, 28–30s timer)
*Chart:* `results/phase7_level2_summary.png`.

| Env | Controller | Succ. % | Col. | Near-Miss `<0.3m` | Path (m) | Final Dist (m) | CM Stop / Slow | Live Pred `p50 / p99` | Sparsity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B** | `B1_Nav2` | `0.0%` | 0 | `446` | 2.15 | 4.02 | `5 / 8` | — | — |
| **B** | `B4_GRU_replay` | **`50.0%`** | 0 | `65` | 4.56 | **`1.92`** | `4 / 7` | **`0.94 / 1.44 ms`** | `0.000` |
| **B** | **`B7_SNN_rep_only`** | **`50.0%`** | 0 | **`38`** | **`3.75`** | `2.29` | `4 / 5` | `4.66 / 10.36 ms` | `0.626` |
| **B** | `B8a_SNN_gate_only` | `0.0%` | 0 | `435` | 2.06 | 4.00 | `4 / 7` | `4.23 / 10.04 ms` | `0.647` |
| **C** | `B1_Nav2` | **`50.0%`** | 0 | `17` | 3.88 | 2.16 | `1 / 4` | — | — |
| **C** | `B4_GRU_replay` | `0.0%` | 0 | `348` | 2.60 | 3.19 | `7 / 14` | **`0.88 / 1.45 ms`** | `0.000` |
| **C** | **`B7_SNN_rep_only`** | **`50.0%`** | 0 | **`14`** | 3.92 | **`2.14`** | **`1 / 5`** | `4.19 / 9.87 ms` | `0.608` |

**Independent safety verification:** `nav2_collision_monitor` acted downstream of raw `/scan` on every episode and maintained **`0` physical collisions** across every Phase 6 and Phase 7 run.

### 5b. Multi-Seed Level-2 Continual-Learning Benchmark (`n=3` matched seeds `[0, 1, 2]`, `192` reset-to-spawn episodes)
*Protocol:* Live Gazebo Sim 8 UI (`gui:=true`), sequential continual-learning matrix **`A_base → B_adapt → C_adapt → A_return`** (4 independent reset-to-spawn goals per stage, 26 s timeout, `pos_weight=1.5`, total memory `≤391,000 B`, `A_base` & `A_return` frozen to probe embodied catastrophic forgetting).  
*Strict Audit:* **48/48 stage runs clean** (`tf_jumps = 0`, `num_rejected = 0`, `collisions = 0`, worker `num_predictions = 903–1,025` across all 36 learned-model stages).  
*Artifacts:* `results/level2_bench_summary.json`, `results/level2_bench_metrics.png`, `results/level2_bench_trajectories.png`.

| Stage (Env) | Controller | Eps | Succ. % `[Wilson 95%]` | SPL `[95% CI]` | Col. | Near/Ep (`<0.3m`) | Min Clr (m) | Jerk | Pred `p50/p99` (ms) | Sparsity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_base` (A)** | `B1_Nav2` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `0.0` | `0.32` | `0.091` | — | `0.000` |
| **`A_base` (A)** | `B4_GRU_replay` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `0.0` | `0.31` | `0.091` | **`0.91 / 1.40`** | `0.000` |
| **`A_base` (A)** | `B7_SNN_rep_only` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `16.3` | `0.28` | **`0.089`** | `4.00 / 9.98` | `0.620` |
| **`A_base` (A)** | `B8a_SNN_gate_only` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `16.2` | `0.28` | `0.090` | `3.82 / 9.73` | `0.620` |
| **`B_adapt` (B)** | `B1_Nav2` | 12 | `58.3% [32, 81]` | `0.576 [0.25, 0.90]` | 0 | **`12.6`** | `0.16` | `0.115` | — | `0.000` |
| **`B_adapt` (B)** | **`B4_GRU_replay`** | 12 | **`75.0% [47, 91]`** | **`0.728 [0.45, 1.00]`** | 0 | `12.7` | `0.16` | `0.110` | **`0.90 / 1.42`** | `0.000` |
| **`B_adapt` (B)** | `B7_SNN_rep_only` | 12 | `66.7% [39, 86]` | `0.654 [0.35, 0.96]` | 0 | `19.7` | `0.16` | **`0.105`** | `4.07 / 9.85` | `0.639` |
| **`B_adapt` (B)** | `B8a_SNN_gate_only` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `22.2` | `0.16` | `0.106` | `4.05 / 10.14` | `0.641` |
| **`C_adapt` (C)** | `B1_Nav2` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `20.6` | `0.16` | `0.121` | — | `0.000` |
| **`C_adapt` (C)** | `B4_GRU_replay` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `23.5` | `0.16` | `0.115` | **`0.93 / 1.46`** | `0.000` |
| **`C_adapt` (C)** | `B7_SNN_rep_only` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `15.9` | `0.16` | `0.112` | `4.37 / 10.08` | `0.621` |
| **`C_adapt` (C)** | **`B8a_SNN_gate_only`** | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | **`13.4`** | `0.16` | **`0.106`** | `3.93 / 9.89` | `0.621` |
| **`A_return` (A)** | `B1_Nav2` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `16.5` | `0.28` | **`0.087`** | — | `0.000` |
| **`A_return` (A)** | `B4_GRU_replay` | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | `8.2` | `0.28` | `0.089` | **`0.87 / 1.40`** | `0.000` |
| **`A_return` (A)** | **`B7_SNN_rep_only`** | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | **`0.0`** | `0.31` | `0.093` | `4.11 / 9.99` | `0.629` |
| **`A_return` (A)** | **`B8a_SNN_gate_only`** | 12 | `50.0% [25, 75]` | `0.500 [0.17, 0.83]` | 0 | **`0.0`** | **`0.32`** | `0.091` | `3.69 / 10.03` | `0.628` |

**Closed-Loop Forgetting Delta (`ΔA = A_return - A_base`, `n=12` paired eps/controller):**
- `B1_Nav2`: `ΔSucc = 0.0 pp`, `ΔSPL = 0.000`, `ΔNear/Ep = +16.5`, `ΔJerk = -0.004` *(reflects MPPI timing variance on static corners)*
- `B4_GRU_replay`: `ΔSucc = 0.0 pp`, `ΔSPL = 0.000`, `ΔNear/Ep = +8.2`, `ΔJerk = -0.002`
- `B7_SNN_rep_only`: `ΔSucc = 0.0 pp`, `ΔSPL = 0.000`, `ΔNear/Ep = -16.3`, `ΔJerk = +0.005`
- `B8a_SNN_gate_only`: `ΔSucc = 0.0 pp`, `ΔSPL = 0.000`, `ΔNear/Ep = -16.2`, `ΔJerk = +0.001`

**Paired Wilcoxon Signed-Rank Tests (episode-level, `n=12`, two-sided, unadjusted):**
- **`B_adapt`:** `B4_GRU_replay` vs `B1_Nav2` SPL `+0.152` (`p=0.2500`); `B7_SNN_rep_only` vs `B1_Nav2` SPL `+0.078` (`p=0.5000`); `B7` vs `B4` SPL `-0.074` (`p=0.7500`); `B8a` vs `B4` SPL `-0.228` (`p=0.2500`). None reach `p < 0.05` at `n=3` seeds.
- **`C_adapt`:** Near-miss reductions for SNN variants vs `B1_Nav2` and `B4_GRU_replay`: `B8a` vs `B1` **`-7.17` near-misses/ep (`p=0.0703`, strongest trend)**, `B8a` vs `B4` `-10.08` (`p=0.1406`), `B7` vs `B1` `-4.67` (`p=0.2734`), `B7` vs `B4` `-7.58` (`p=0.3164`).
- **`A_base` & `A_return`:** All 4 controllers achieve identical `50.0%` success / `SPL = 0.500`; `±16` near-miss swings also appear in stateless `B1_Nav2`, confirming they reflect MPPI grazing variance near a single static corner rather than catastrophic forgetting.
- **Note on novelty gate behavior:** During online adaptation in `B_adapt` and `C_adapt`, `B8a_SNN_gate_only`'s mean novelty gain dropped to **`0.305` (Env B)** and **`0.313` (Env C)** — throttling plasticity substantially — which aligns with its lower `B_adapt` success (`50.0%` vs `B7`'s `66.7%` and `B4`'s `75.0%`) alongside fewer `C_adapt` near-misses (`13.4/ep`, lowest jerk `0.106`).
- **Software latency trade-off:** On CPU, `B4_GRU_replay` (`p50 ~0.90 ms`, `p99 ~1.42 ms`) is **~4.3–4.7× faster** than `T=8` SNN (`p50 ~3.7–4.4 ms`, `p99 ~9.9–10.1 ms`), both well inside Nav2's `10 Hz` control cadence.

---

## 6. Known Limitations & Honest Framing
1. **Software-only:** No physical Loihi 2 / SpiNNaker2 / Akida power or latency measurements.
2. **Offline warm-start disclosed:** SNN (`B5–B8`) used surrogate-gradient BPTT on Stage 0 only; online adaptation (`B6–B8`) is strictly gradient-free 3-factor local plasticity.
3. **Level-2 statistical power & goal ceiling:** With `n=3` matched seeds (`12` episodes/controller/stage, `26 s` timeout), 2 of the 4 Env A/C goals time out deterministically under the shared Nav2 MPPI budget (`50.0%` ceiling), and no pairwise Wilcoxon comparison crosses `p < 0.05` (strongest trend: `B8a` vs `B1` near-misses on `Env C`, `p=0.0703`). Expanding to `≥5–10` seeds with harder/longer-timeout layouts and deterministic lockstep stepping is recommended for journal submission.
4. **2D LiDAR + odom only:** Event cameras, IMUs, and depth cameras remain future extensions (already structurally supported via `TorQ-R1` xacro flags).

## 7. Exact Reproduction Commands
```bash
# Unit tests (foundation invariants, byte ceilings, delayed labels, Horowitz math)
PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v

# Regenerate SDF worlds & build ROS 2 packages (100% Python)
.venv/bin/python scripts/generate_worlds.py
source /opt/ros/jazzy/setup.bash && colcon build --symlink-install

# Strict total-byte-matched Level-1 ablation (5 seeds, ABCA + CBAC)
PYTHONPATH= .venv/bin/python still_ml/runners/run_phase6_ablation.py --seeds 0 1 2 3 4 --target-total-bytes 391000 --device cpu

---

## 8. STILL v2 & Upgraded Physics/ROS 2 Research Results (Final Authoritative Study)

> **Important Erratum on Sections 5 / 5b (v1 Stack):**  
> During the v2 physics audit, we discovered that Gazebo Sim 8 publishes `contact` sensor wrenches on `/world/<w>/model/still_r1/link/base_footprint/sensor/chassis_contact/contact` rather than `/bumper/contacts`. Consequently, **v1 `collisions = 0` values in Sections 5 and 5b were listening to an empty topic.** All v2 results below use the **verified live `bumper_contact_bridge`** (confirmed **`ROS_BUMPER_HITS=745`** on intentional wall impact), along with exact primitive collisions (replacing 130k+ STL triangles), 2-driven-wheel `DiffDrive` (`1.5 N·m`, real wheel odometry), `nav2_map_server` + `nav2_amcl`, exact rectangular `footprint` (`consider_footprint: true`), polygon `collision_monitor`, zero double-counted LiDAR noise, and `tf_jumps = 0`.

### 8a. Shared Upgraded Gazebo UI Datasets (`results/episodes_v2/`, 1.7 MB, `tf_jumps = 0`)
| Env | Samples (`76`-dim) | `pos_rate` | Real Physical Contact Ticks | Goals Succeeded |
|---|---:|---:|---:|---:|
| **`A`** (static) | `1,459` | `0.067` | `0` | `10 / 10` |
| **`B`** (3 movers) | `1,567` | `0.076` | `60` | `9 / 10` |
| **`C`** (6 movers + noise/dropouts) | `1,699` | `0.145` | `63` | `8 / 10` |
| **`U`** (unseen holdout) | `1,579` | `0.119` | `18` | `10 / 10` |

### 8b. Level-1 v2 Benchmark (`n=15` matched seeds × 3 curricula × 20 models = `900` runs)
*Artifacts:* `results/level1_v2_summary.json`, `results/level1_v2_pareto.png`, `results/level1_v2_ablation.png`.  
*STILL v2 architecture:* [still_v2.py](file:///home/akszayan/STILL_ws/still_ml/snn/still_v2.py) — direct analog input, heterogeneous learnable `PLIF` (`β∈[0.50, 0.96]`), persistent streaming membrane state (`T=4`), non-spiking leaky `V_mem` readout + `TMC` (ICML 2025), **OTTT neuron-local pre-synaptic traces (`1,376 B`, −98.4% vs v1's `84,672 B`)**, 3-layer zero-backprop online plasticity (`fc1`, `fc2`, `readout`), local per-neuron RMS scaling, per-neuron metaplasticity (`TACOS` / `CLP-SNN`), and soft astrocyte gate (`AGMP`, `g_min=0.35`).

| Model | Bytes | `ABCA` AUROC / Brier / ECE / `U` | `CBAC` AUROC / Brier / ECE / `U` | `ABCBCA` AUROC / Brier / ECE / `U` | SpkSp | CPU `p50` |
|---|---:|---|---|---|---:|---:|
| `GRU_no_replay` | `129,168` | `0.748` / `0.1372` / `0.1347` / `0.467` | `0.515` / `0.1108` / `0.0783` / `0.621` | `0.750` / `0.1449` / `0.1421` / `0.436` | `0.000` | `0.19 ms` |
| `GRU_rep_256k` | `390,908` | `0.832` / `0.0898` / `0.0791` / `0.648` | `0.904` / `0.0673` / `0.0542` / `0.806` | `0.847` / `0.0893` / `0.0796` / `0.696` | `0.000` | `0.21 ms` |
| `GRU_rep_1M` | `1,177,508` | `0.827` / `0.0907` / `0.0801` / `0.609` | `0.904` / `0.0674` / `0.0539` / `0.818` | `0.845` / `0.0899` / `0.0790` / `0.681` | `0.000` | `0.21 ms` |
| `GRU_rep_4M` | `4,323,448` | `0.824` / `0.0887` / `0.0764` / `0.632` | `0.906` / `0.0674` / `0.0537` / `0.816` | `0.849` / `0.0892` / `0.0785` / `0.692` | `0.000` | `0.21 ms` |
| `SNNv1_no_replay` | `221,344` | `0.810` / `0.0837` / `0.0646` / `0.797` | `0.896` / `0.0711` / `0.0550` / `0.759` | `0.813` / `0.0824` / `0.0631` / `0.788` | `0.63–0.67` | `1.35 ms` |
| `SNNv1_rep_256k` | `390,624` | `0.825` / `0.0797` / `0.0586` / `0.836` | `0.903` / `0.0662` / `0.0434` / `0.793` | `0.831` / `0.0804` / `0.0634` / `0.818` | `0.63–0.67` | `1.38 ms` |
| `SNNv2_no_replay` | `141,876` | `0.779` / `0.1006` / `0.0884` / `0.575` | `0.769` / `0.0952` / `0.0588` / `0.541` | `0.754` / `0.1036` / `0.0834` / `0.461` | `0.54–0.57` | `0.87 ms` |
| **`SNNv2_fc1_256k`** | **`390,408`** | **`0.891`** / `0.0746` / `0.0591` / **`0.837`** | `0.910` / `0.0703` / `0.0513` / `0.810` | **`0.894`** / **`0.0746`** / `0.0577` / **`0.820`** | `0.54–0.56` | `0.79 ms` |
| **`SNNv2_full_256k`** | **`391,656`** | `0.878` / **`0.0742`** / **`0.0567`** / **`0.837`** | `0.908` / `0.0678` / `0.0451` / **`0.822`** | `0.885` / `0.0751` / **`0.0556`** / `0.805` | `0.58–0.59` | `0.77 ms` |
| **`SNNv2_full_1M`** | `1,190,216` | `0.878` / **`0.0741`** / `0.0565` / `0.835` | **`0.911`** / **`0.0667`** / **`0.0424`** / `0.817` | `0.886` / **`0.0749`** / **`0.0548`** / `0.804` | `0.58–0.59` | `0.75 ms` |
| **`SNNv2_full_4M`** | `4,336,156` | `0.877` / `0.0754` / `0.0587` / **`0.838`** | **`0.911`** / **`0.0667`** / `0.0427` / `0.815` | `0.885` / `0.0759` / `0.0562` / `0.808` | `0.58–0.59` | `0.70 ms` |

**Key Paired Wilcoxon Tests (`n=15` seeds, min possible `p = 6.104e-05`):**
- **`SNNv2_full_256k` vs `GRU_rep_256k`:** `ABCA` **`+0.0459` AUROC (`p=6.10e-5`)**, **`-0.0157` Brier (`p=1.22e-4`)** · `ABCBCA` **`+0.0374` (`p=1.16e-3`)**, **`-0.0143` Brier (`p=6.10e-5`)** · `CBAC` `+0.0047` (`p=0.121`), and at `1 MiB` **`+0.0076` (`p=8.55e-4`)** / `4 MiB` **`+0.0057` (`p=0.022`)**.
- **`SNNv2_full_256k` vs `SNNv1_rep_256k`:** `ABCA` **`+0.0528` (`p=6.10e-5`)** · `CBAC` **`+0.0051` (`p=1.53e-3`)** · `ABCBCA` **`+0.0539` (`p=6.10e-5`)**.
- **Clean ablations (`p=6.10e-5`):** Direct encoding crushed `delta_rate` (`+0.031–0.035`); symmetric `W^T` feedback beat fixed random `eRBP` (`+0.024–0.058`); plastic `fc1` boosted `ABCA` `+0.053` & `ABCBCA` `+0.046` (while hurting rehearsal-free `CBAC` vs frozen-`fc1` v1 — a clear stability rule); `T=4` nearly matched `T=8` at ~1.5× lower latency.
- **Modeled 45 nm Dynamic Energy (Algorithm Track, NOT measured):** `GRU INT8 = 0.404 µJ`, `SNN v2 T=4 direct packed = 1.057 µJ` (`1.64×` better than `GRU FP32 1.733 µJ`, `2.6×` worse than `INT8 GRU` because direct input keeps `fc1` dense over `T=4`), `SNN v1 T=8 packed = 1.237 µJ`, `1 ms SRAM leakage = 3.223 µJ`. `System Track: not reported`.

### 8c. Level-2 v2 Closed-Loop Benchmark (`n=3` matched seeds, `72/72` clean stages, `288` episodes, Gazebo UI)
*Artifacts:* `results/level2_v2_summary.json`, `results/level2_v2_metrics.png`, `results/level2_v2_trajectories.png`.  
*Audit:* `72/72` clean (`tf_jumps = 0`, `num_rejected = 0`, worker `num_predictions ∈ [826, 1294]`), `45 s` timeout, real `DiffDrive` odom + `AMCL` + `map_server` + exact rectangular `footprint` + live `/bumper/contacts`.

| Stage (Env) | Controller | Succ. % `[W95%]` | SPL `[95% CI]` | Col. Eps | Near/Ep | Min Clr (m) | Jerk | `p50/p99` (ms) | Bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_base` (A)** | `B1_Nav2` | `100.0% [76,100]` | `0.979 [0.96,1.00]` | `0/12` | `15.8` | `0.24` | `0.070` | — | `0` |
| **`A_base` (A)** | `B3_GRU_no_replay` | `100.0% [76,100]` | `0.978 [0.96,1.00]` | `0/12` | `11.7` | `0.23` | `0.070` | `0.91/1.36` | `129,168` |
| **`A_base` (A)** | `B4_GRU_replay` | `100.0% [76,100]` | `0.976 [0.96,0.99]` | `0/12` | **`9.7`** | `0.24` | `0.071` | **`0.88/1.30`** | `390,908` |
| **`A_base` (A)** | `V2_no_replay` | `100.0% [76,100]` | `0.978 [0.96,1.00]` | `0/12` | `11.5` | `0.23` | **`0.068`** | `2.02/3.97` | `141,876` |
| **`A_base` (A)** | `V2_full_256k` | `100.0% [76,100]` | `0.974 [0.95,0.99]` | `0/12` | `14.2` | `0.21` | `0.071` | `2.18/3.94` | `391,656` |
| **`A_base` (A)** | `V2_full_1M` | `100.0% [76,100]` | `0.971 [0.95,0.99]` | `0/12` | `11.9` | **`0.26`** | `0.069` | `2.14/4.00` | `1,190,216` |
| **`B_adapt` (B)** | `B1_Nav2` | `100.0% [76,100]` | `0.982 [0.96,1.00]` | `4/12` | `21.0` | `0.16` | `0.106` | — | `0` |
| **`B_adapt` (B)** | `B3_GRU_no_replay` | `100.0% [76,100]` | `0.982 [0.96,1.00]` | `4/12` | **`12.7`** | `0.16` | **`0.101`** | `0.91/1.36` | `129,168` |
| **`B_adapt` (B)** | `B4_GRU_replay` | `100.0% [76,100]` | `0.981 [0.96,1.00]` | `6/12` | `15.5` | `0.16` | `0.109` | **`0.71/1.05`** | `390,908` |
| **`B_adapt` (B)** | `V2_no_replay` | `100.0% [76,100]` | **`0.984 [0.97,1.00]`** | `6/12` | `13.1` | `0.16` | `0.108` | `2.13/4.02` | `141,876` |
| **`B_adapt` (B)** | `V2_full_256k` | `100.0% [76,100]` | `0.981 [0.96,1.00]` | `6/12` | `16.2` | `0.16` | `0.108` | `2.14/4.01` | `391,656` |
| **`B_adapt` (B)** | `V2_full_1M` | `100.0% [76,100]` | `0.982 [0.96,1.00]` | `4/12` | `12.9` | `0.16` | `0.103` | `1.76/3.87` | `1,190,216` |
| **`C_adapt` (C)** | `B1_Nav2` | `83.3% [55,95]` | `0.815 [0.57,1.00]` | `5/12` | `83.1` | `0.16` | `0.132` | — | `0` |
| **`C_adapt` (C)** | `B3_GRU_no_replay` | **`100.0% [76,100]`** | **`0.981 [0.96,1.00]`** | `5/12` | **`43.8`** | `0.16` | `0.140` | `0.91/1.36` | `129,168` |
| **`C_adapt` (C)** | `B4_GRU_replay` | **`100.0% [76,100]`** | `0.974 [0.95,1.00]` | `5/12` | `64.2` | `0.16` | `0.139` | **`0.72/1.03`** | `390,908` |
| **`C_adapt` (C)** | `V2_no_replay` | **`100.0% [76,100]`** | `0.978 [0.96,1.00]` | `6/12` | `54.9` | `0.16` | `0.139` | `2.13/3.94` | `141,876` |
| **`C_adapt` (C)** | **`V2_full_256k`** | **`100.0% [76,100]`** | `0.973 [0.95,0.99]` | `6/12` | `50.8` | `0.16` | **`0.124`** | `2.16/3.99` | `391,656` |
| **`C_adapt` (C)** | `V2_full_1M` | **`100.0% [76,100]`** | `0.979 [0.96,1.00]` | `6/12` | `60.1` | `0.16` | `0.167` | `1.91/3.95` | `1,190,216` |
| **`A_return` (A)** | `B1_Nav2` | `100.0% [76,100]` | `0.969 [0.95,0.99]` | `0/12` | `18.8` | `0.18` | `0.080` | — | `0` |
| **`A_return` (A)** | `B3_GRU_no_replay` | **`91.7% [65,99]`** | **`0.890 [0.71,1.00]`** | `0/12` | **`48.7`** | **`0.16`** | `0.074` | `0.86/1.28` | `129,168` |
| **`A_return` (A)** | **`B4_GRU_replay`** | `100.0% [76,100]` | **`0.978 [0.96,1.00]`** | `0/12` | **`9.2`** | `0.21` | **`0.065`** | **`0.70/1.02`** | `390,908` |
| **`A_return` (A)** | **`V2_no_replay`** | `100.0% [76,100]` | `0.971 [0.95,0.99]` | `0/12` | `16.2` | `0.23` | `0.068` | `2.10/3.87` | `141,876` |
| **`A_return` (A)** | `V2_full_256k` | `100.0% [76,100]` | `0.962 [0.94,0.99]` | `0/12` | `31.0` | `0.17` | `0.078` | `2.14/3.95` | `391,656` |
| **`A_return` (A)** | **`V2_full_1M`** | `100.0% [76,100]` | `0.972 [0.95,0.99]` | `0/12` | `16.2` | **`0.26`** | `0.070` | `1.83/3.90` | `1,190,216` |

**Closed-Loop Forgetting (`ΔA = A_return - A_base`, `n=12` eps/controller):**
- **`B3_GRU_no_replay`:** **`ΔSucc = -8.3 pp`, `ΔSPL = -0.088`, `ΔNear/Ep = +37.0`** *(ONLY controller that suffered closed-loop forgetting!)*
- **`V2_no_replay`:** `ΔSucc = 0.0 pp`, `ΔSPL = -0.008`, `ΔNear/Ep = +4.7` *(vs `B3`: **`-32.5` near/ep, `p=0.0938`** — zero replay!)*
- **`B4_GRU_replay`:** `ΔSucc = 0.0 pp`, `ΔSPL = +0.002`, `ΔNear/Ep = -0.4` *(beats `V2_full_256k` `A_return` SPL `+0.016, p=0.0312`)*
- **`V2_full_1M`:** `ΔSucc = 0.0 pp`, `ΔSPL = +0.001`, `ΔNear/Ep = +4.3` *(best `A_return` clearance `0.26 m`)*

**Additional Reproduction Commands (v2):**
```bash
PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v
PYTHONPATH= .venv/bin/python still_ml/runners/run_level1_v2.py --ep-dir results/episodes_v2 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --workers 10
PYTHONUNBUFFERED=1 ./scripts/run_level2_v2_matrix.sh "0 1 2" 45 4
PYTHONPATH= .venv/bin/python scripts/analyze_level2_v2.py
```

---

## 9. Tier-1 Reviewer-Proof Benchmark (`DER++`, `A-GEM`, `MLP`, `TCN`, `Joint`, *NeuroBench*, `rliable`)
*Artifacts:* `results/tier1_bench_summary.json`, `results/tier1_iqm_all14.png`, `results/tier1_rliable_profiles.png`, `results/tier1_calibration_reliability.png`.  
*Protocol:* `n=15` matched seeds × 3 curricula (`ABCA`, `CBAC`, `ABCBCA`) = **`45` runs/model (`630` total)** on `results/episodes_v2/`, exact byte accounting, `10,000` stratified bootstraps (`rliable` IQM), and **Holm-Bonferroni** family-wise error correction.

### 9a. `rliable` Aggregate Rankings (`n=45` runs/model, `10k` Stratified Bootstraps)
| Model | Params | Total B | **IQM AUROC `[95% CI]`** ↑ | **IQM Brier `[95% CI]`** ↓ | Role / Takeaway |
|---|---:|---:|---:|---:|---|
| **`SNNv2_Joint`** | `33,937` | `138,036` | **`0.898 [0.897, 0.901]`** | `0.0715 [0.0707, 0.0723]` | Upper bound (interleaved offline) |
| **`GRU_Joint`** | `32,228` | `129,168` | `0.885 [0.882, 0.888]` | `0.0711 [0.0701, 0.0723]` | Upper bound (interleaved offline) |
| **`MLP_rep_256k`** | `33,632` | `390,748` | **`0.885 [0.883, 0.888]`** | **`0.0712 [0.0698, 0.0726]`** | **Strongest online baseline** *(no RNN state mismatch; uses `ΔLiDAR`!)* |
| **`SNNv2_fc1_256k`** | `33,937` | `390,408` | **`0.876 [0.873, 0.879]`** | `0.0755 [0.0745, 0.0765]` | Best online SNN (zero backprop!) |
| **`SNNv2_full_1M`** | `33,937` | `1,190,216` | `0.867 [0.864, 0.869]` | `0.0743 [0.0737, 0.0753]` | Full STILL v2 (`1 MiB` replay) |
| **`SNNv2_full_256k`** | `33,937` | `391,656` | `0.865 [0.862, 0.868]` | `0.0747 [0.0738, 0.0757]` | Full STILL v2 (`256 KiB` replay) |
| **`SNNv2_DERpp_256k`** | `33,937` | `391,328` | `0.858 [0.855, 0.860]` | `0.0763 [0.0755, 0.0771]` | Zero-backprop `DER++` SNN |
| `GRU_rep_256k` | `32,228` | `390,908` | `0.844 [0.835, 0.852]` | `0.0800 [0.0790, 0.0814]` | Classic GRU + ER |
| `MLP_DERpp_256k` | `33,632` | `390,624` | `0.828 [0.825, 0.831]` | `0.0761 [0.0754, 0.0768]` | Logit distillation over-anchored `A→B/C` |
| `GRU_DERpp_256k` | `32,228` | `390,700` | `0.812 [0.808, 0.816]` | `0.0793 [0.0785, 0.0802]` | Over-anchored `A→B/C` |
| `GRU_DERpp_1M` | `32,228` | `1,177,712` | `0.812 [0.807, 0.816]` | `0.0784 [0.0778, 0.0791]` | More memory didn't fix anchoring |
| `SNNv1_rep_256k` | `33,632` | `390,624` | `0.794 [0.792, 0.796]` | `0.0799 [0.0796, 0.0804]` | v1 baseline (dense trace tax) |
| `GRU_AGEM_256k` | `32,228` | `390,908` | `0.719 [0.711, 0.725]` | `0.1214 [0.1134, 0.1303]` | Over-constrained in task-free stream |
| `TCN_rep_256k` | `29,348` | `390,772` | `0.713 [0.690, 0.734]` | `0.1234 [0.1163, 0.1347]` | Unstable under online single-step updates |

**Key Honest Scientific Finding (`MLP_rep_256k` discovery!):**  
Because `x_t` already contains frame-to-frame closing speed (`ΔLiDAR`), **`MLP_rep_256k` (`33,632` exact parity, Adam + ER) beat ALL online learners (`IQM AUROC = 0.885`, `0.022 ms`, `44,815 Hz`)** by avoiding recurrent state mismatch across single-step online updates (`h=None` train vs `h_t` eval). Meanwhile, **`SNNv2_Joint` (`0.898`) beat `GRU_Joint` (`0.885`)**, and **online zero-backprop `STILL v2` crushed every recurrent, convolutional, `DER++`, and `A-GEM` baseline** (`p_holm ≤ 6.11e-6`!).

### 9b. Holm-Bonferroni Corrected Paired Wilcoxon Tests (`n=45` matched runs)
| Comparison | `dAUROC` | `p_holm` (AUROC) | `dBrier` | `p_holm` (Brier) |
|---|---:|---:|---:|---:|
| `SNNv2_full_256k` vs `GRU_rep_256k` | **`+0.0229`** | **`6.11e-06`** | **`-0.0069`** | **`3.76e-06`** |
| `SNNv2_full_256k` vs `GRU_DERpp_256k` | **`+0.0459`** | **`1.22e-10`** | **`-0.0040`** | **`1.42e-05`** |
| `SNNv2_full_256k` vs `GRU_AGEM_256k` | **`+0.1838`** | **`5.12e-13`** | **`-0.0503`** | **`5.12e-13`** |
| `SNNv2_full_256k` vs `MLP_DERpp_256k` | **`+0.0323`** | **`1.22e-10`** | `-0.0006` | `0.1856` |
| `SNNv2_full_256k` vs `TCN_rep_256k` | **`+0.1640`** | **`5.12e-13`** | **`-0.0721`** | **`5.12e-13`** |
| `SNNv2_DERpp_256k` vs `GRU_DERpp_256k` | **`+0.0405`** | **`8.53e-12`** | **`-0.0030`** | **`5.06e-05`** |
| `SNNv2_full_1M` vs `GRU_DERpp_1M` | **`+0.0465`** | **`7.56e-12`** | **`-0.0038`** | **`4.04e-08`** |
| `SNNv2_full_256k` vs `SNNv1_rep_256k` | **`+0.0571`** | **`4.80e-11`** | **`-0.0031`** | **`5.74e-04`** |

### 9c. *NeuroBench* (*Nature Comm.* Feb 2025) Static + Workload Snapshot (`ABCA`)
`System Track: not reported (software-only, no physical neuromorphic hardware measured).`  
*(All models: `connection_sparsity = 0.0`.)*

| Model | Params | Exec Steps `T` | Spike-Layer Sparsity | MACs / SynOps | NeuronOps | AUROC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GRU_rep_256k` | `32,228` | `1` | `0.000` | `31,744 MACs` | `256` | `0.820` | `0.0874` | `0.0704` |
| `MLP_rep_256k` | `33,632` | `1` | `0.000` | `33,328 MACs` | `268` | `0.872` | `0.0741` | `0.0485` |
| `TCN_rep_256k` | `29,348` | `1` | `0.000` | `136,704 MACs` | `640` | `0.687` | `0.1805` | `0.1795` |
| `SNNv1_rep_256k` | `33,632` | `8` | `0.633` | `97,760 SynOps` | `2,144` | `0.769` | `0.0827` | **`0.0380`** |
| `SNNv2_full_256k` | `33,937` | `4` | `0.580` | `84,196 SynOps` | `1,216` | `0.850` | `0.0770` | `0.0482` |

### 9d. Measured Software Runtime Profile (Laptop CPU, `torch.set_num_threads(1)`, NOT Neuromorphic HW)
*Peak RSS:* `611.6 MiB` (Python + PyTorch + benchmark harness).
| Architecture | `p50` (ms) | `p95` (ms) | `p99` (ms) | Throughput (Hz) |
|---|---:|---:|---:|---:|
| `MLP (160/108)` | **`0.022`** | **`0.023`** | **`0.026`** | **`44,815 Hz`** |
| `GRU (64h)` | `0.055` | `0.063` | `0.075` | `17,779 Hz` |
| `TCN (k=3, w=5)` | `0.140` | `0.154` | `0.228` | `7,005 Hz` |
| `STILL v2 (T=4)` | `0.445` | `0.472` | `0.503` | `2,241 Hz` |
| `STILL v1 (T=8)` | `0.855` | `0.886` | `0.901` | `1,173 Hz` |

*(Reproduce Tier-1: `PYTHONPATH= .venv/bin/python still_ml/runners/run_tier1_bench.py --ep-dir results/episodes_v2 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --workers 10`)*

---

## 10. Fair Continual-Learning Stress-Proof Suite (`0 B → 256 KiB`, Raw `40`-dim, `kWTA`, Sparse Labels)
*Artifacts:* `results/stress_proof_summary.json`, `results/stress_phase_diagram.png`, `results/stress_kwta_sparse.png`.  
*Protocol:* `n=15` matched seeds × 3 curricula (`ABCA`, `CBAC`, `ABCBCA`) = **`45` runs/point**, `10,000` stratified bootstraps (`rliable` IQM), Holm-Bonferroni corrected paired Wilcoxon tests. Why this matters: at `460 B/entry`, `256 KiB` holds `569` frames (`12%` of the `4,725`-frame `A+B+C` stream), masking true lifelong memory pressure. This suite maps the **exact phase boundary** from `0%` to `12%` replay, drops precomputed `ΔLiDAR` (`40`-dim raw stream), sweeps soft `kWTA` sparsity, and tests sparse delayed supervision (`10%–25%` labeled frames).

### 10a. Replay-Scarce Lifelong Curve (`76`-dim, `n=45` runs/pt)
| Replay Bytes (% of Stream) | `MLP` IQM / Brier / `Δ1st` | `GRU` IQM / Brier / `Δ1st` | `SNNv2_full` IQM / Brier / `Δ1st` | `SNNv2_frozen_fc1` IQM / Brier / `Δ1st` | Winner & `p_holm` (vs `MLP` / vs `GRU`) |
|---:|---|---|---|---|---|
| **`0 B` (`0.0%`)** | `0.684` / `0.1653` / `-0.155` | `0.667` / `0.1289` / `-0.111` | **`0.713`** / **`0.1028`** / **`-0.086`** | **`0.724`** / **`0.0930`** / **`-0.076`** | **STILL v2** (`V2_frz1` `+0.069, p=1.95e-10`; `V2_full` `+0.059, p=7.17e-8`) |
| `4 KiB` (`0.2%`) | `0.763` / `0.0953` / `-0.066` | `0.746` / `0.0926` / `-0.030` | `0.755` / **`0.0927`** / `-0.055` | `0.745` / `0.0929` / `-0.054` | Tie vs `MLP` (`p=1.00`) |
| `8 KiB` (`0.4%`) | `0.810` / `0.0890` / `-0.034` | `0.778` / `0.0891` / `-0.027` | **`0.815`** / **`0.0862`** / `-0.031` | `0.792` / **`0.0841`** / **`-0.023`** | Tie vs `MLP` (`p=1.00`); beats `GRU` (`+0.034, p=1.61e-7`) |
| `16 KiB` (`0.7%`) | `0.829` / `0.0838` / `-0.016` | `0.794` / `0.0858` / `-0.024` | **`0.833`** / **`0.0813`** / `-0.027` | `0.803` / **`0.0803`** / `-0.021` | Tie vs `MLP` (`p=1.00`); beats `GRU` (`+0.032, p=4.56e-7`) |
| `32 KiB` (`1.5%`) | **`0.853`** / `0.0798` / `+0.010` | `0.804` / `0.0854` / `-0.005` | `0.852` / **`0.0787`** / `-0.005` | `0.811` / `0.0790` / `-0.011` | Tie vs `MLP` (`p=1.00`); beats `GRU` (`+0.047, p=1.59e-12`) |
| `64 KiB` (`3.0%`) | **`0.871`** / **`0.0756`** / `+0.018` | `0.820` / `0.0828` / `-0.006` | `0.859` / `0.0778` / `-0.003` | `0.818` / `0.0777` / `-0.015` | `MLP` ahead (`-0.013, p=1.28e-4`); beats `GRU` (`+0.040, p=4.60e-12`) |
| `256 KiB` (`12%`) | **`0.886`** / **`0.0712`** / `+0.023` | `0.837` / `0.0821` / `+0.004` | `0.865` / `0.0752` / `+0.000` | `0.824` / `0.0762` / `-0.010` | `MLP` ahead (`-0.019, p=5.08e-9`); beats `GRU` (`+0.029, p=8.13e-11`) |

*(Note: `0 B` unseen `Env U` AUROC: `SNNv2_frozen_fc1 0.526` / `SNNv2_full 0.506` vs `GRU 0.505` vs `MLP 0.455`. `Δ1st` = final first-environment AUROC minus Stage-0 baseline.)*

### 10b. Raw-Stream Temporal-Memory Test (`40`-dim, NO `ΔLiDAR`, `n=45` runs/pt)
*Offline Joint upper bounds (`40`-dim, `ABCA`, `n=15`):* `MLP_Joint = 0.903 [0.901, 0.904]` · `SNNv2_Joint = 0.894 [0.892, 0.896]` · `GRU_Joint = 0.876 [0.868, 0.881]`.

| Replay Bytes | `MLP` | `GRU` | `TCN` | `SNNv2_full` | `SNNv2_frozen_fc1` | `SNNv2` vs `MLP` / `GRU` / `TCN` (`p_holm`) |
|---:|---:|---:|---:|---:|---:|---|
| **`0 B`** | `0.676` | `0.676` | `0.678` | **`0.716`** | **`0.731`** | **`V2_frz1`: `+0.081` vs `MLP` (`1.14e-12`), `+0.081` vs `GRU` (`3.30e-10`)** · `V2_full`: `+0.068` (`4.14e-7`) |
| `16 KiB` | **`0.852`** | `0.802` | `0.711` | `0.846` | `0.822` | Tie vs `MLP` (`p=0.10`); beats `GRU` (`+0.042, 1.99e-11`), `TCN` (`+0.140, 1.14e-12`) |
| `64 KiB` | **`0.873`** | `0.822` | `0.692` | `0.861` | `0.836` | `MLP` ahead (`-0.012, 1.11e-4`); beats `GRU` (`+0.041, 2.56e-12`), `TCN` (`+0.168, 1.14e-12`) |
| `256 KiB` | **`0.883`** | `0.830` | `0.723` | `0.865` | `0.837` | `MLP` ahead (`-0.015, 6.92e-8`); beats `GRU` (`+0.037, 1.14e-12`), `TCN` (`+0.148, 1.14e-12`) |

*Key honest discovery:* Even without `ΔLiDAR`, `MLP_Joint (40d)` still hit `0.903`, showing our current proximity-based risk labels are strongly spatial/Markovian — so the dominant advantage of STILL v2 appears in the **memory-scarce (`0 B → 32 KiB`) and zero-backprop stability** regimes rather than temporal-sequence decoding alone.

### 10c. Soft `kWTA` Sparsity Sweep (`ABCA`, `n=15`) & Sparse Supervision (`76`-dim, `n=45`)
- **Soft `kWTA` (`0 B` replay):** `dense (0.00): 0.716 [0.710, 0.723]` → `k=0.20: 0.724 [0.720, 0.731]` → **`k=0.35: 0.733 [0.728, 0.737]`** *(non-overlapping 95% CIs — sparsity helps stability when replay is absent!)*. With replay (`256 KiB`), dense (`0.849`) beats `kWTA` (`0.792–0.815`).
- **Sparse supervision (`0 B` replay):** `lp=0.25`: `SNNv2_full 0.786` > `SNNv2_frozen_fc1 0.775` > `MLP 0.760` > `GRU 0.731`; `lp=0.10`: `SNNv2_full 0.791` > `SNNv2_frozen_fc1 0.783` > `MLP 0.780` > `GRU 0.742` *(numeric win; `p_holm=0.29` vs `MLP`)*. At `16 KiB, lp=0.10`: `SNNv2_full 0.811` crushes `GRU 0.780` (`p_holm=7.93e-9`) and closely trails `MLP 0.824` (`p_holm=0.0265`).

*(Reproduce Stress-Proof Suite: `PYTHONPATH= .venv/bin/python still_ml/runners/run_stress_proof.py --ep-dir results/episodes_v2 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --curricula ABCA CBAC ABCBCA --workers 10`)*

---

## 11. Publication-Readiness Audit (`Adam` vs `SGD`, True Persistent RAM, LOO Ablation, Occluded Intersection, Separated Latency)
*Artifacts:* `results/pub_upgrade_summary.json`, `docs/figures/fig10_total_memory_and_sgd.png`, `docs/figures/fig11_loo_and_occluded.png`, `docs/figures/fig12_separated_latency.png`.

### 11a. Exact Total Persistent Memory Audit (`0 B` Replay — Weights + State + Optimizer/Meta)
| Model | Weights (B) | Activation/Thr State (B) | Optimizer `m+v` (B) | Plasticity Meta (B) | **True Total Persistent (B)** |
|---|---:|---:|---:|---:|---:|
| **`STILL` (`OTTT+Meta+AGMP`)** | `135,748` | `2,288` | **`0`** | **`3,840`** | **`141,876` (`138.6 KiB`)** |
| `MLP (SGD)` | `134,528` | `0` | `0` | `0` | `134,528` (`131.4 KiB`) |
| `GRU (SGD)` | `128,912` | `256` | `0` | `0` | `129,168` (`126.1 KiB`) |
| `TCN (Adam)` | `117,392` | `1,520` | `234,784` | `0` | `353,696` (`345.4 KiB`) |
| `GRU (Adam)` | `128,912` | `256` | `257,824` | `0` | `386,992` (`377.9 KiB`) |
| `MLP (Adam)` | `134,528` | `0` | **`269,056`** | `0` | **`403,584` (`394.1 KiB`)** |

*Key correction:* Earlier `total_bytes` reporting omitted Adam's FP32 `m + v = 2×W` buffers. `STILL`'s entire persistent plasticity state (`1,376 B` traces + `1,216 B` RMS + `1,216 B` metaplasticity + `32 B` AGMP gate = `3,840 B`) is **`~70×` smaller than Adam's `269,056 B`**.

### 11b. Fine-Grained Replay Crossover (`0 B → 64 KiB`, `Adam` vs `SGD` vs `STILL`, `n=45` runs/pt)
- **`0 B` replay:** `MLP (SGD, 0.794)` & `GRU (SGD, 0.766)` beat both `STILL (0.713–0.724)` and `Adam (0.687 / 0.667)` (`p_holm=2.56e-12` vs `STILL_full`). Adaptive per-neuron scaling (Adam or local RMS) destabilizes `0 B` continual updates!
- **`8–64 KiB` replay (`~150–206 KiB` true persistent RAM for `STILL`):** `SGD` flatlines (`MLP_SGD 0.805–0.812`, `GRU_SGD 0.782–0.787`), while **`STILL` surges to `0.815 (8K) → 0.829 (12K) → 0.833 (16K) → 0.852 (32K) → 0.860 (48K) → 0.859 (64K)`**, crushing `MLP_SGD` (`+0.032` at `32K`, `p_holm=3.11e-6`; `+0.037` at `64K`, `p_holm=1.56e-9`) and `GRU_SGD` (`+0.035` to `+0.062`, `p_holm ≤ 2.96e-4`) — while statistically tying `MLP (Adam)` (`p_holm=1.00` at `8K–32K`) using **`~258 KiB` less persistent RAM**.

### 11c. Leave-One-Out `STILL` Ablation (`n=45` runs/pt, `p_holm` vs `Full`)
| Variant Removed / Added | `0 B` IQM (`Δ` / `p_holm`) | `16 KiB` IQM (`Δ` / `p_holm`) | Causal Role |
|---|---|---|---|
| **`Full STILL`** | `0.713` (ref) | `0.833` (ref) | Baseline |
| `− Local RMS` (`1.2 KiB`) | `0.746` (`+0.0456` / **`4.52e-8`**) | `0.782` (`−0.0417` / **`2.39e-12`**) | **Double-edged:** hurts `0 B`, drives `16K` leap |
| `− AGMP Gate` (`32 B`) | `0.687` (`−0.0242` / **`7.76e-9`**) | `0.833` (`+0.0007` / `1.00`) | **Essential at `0 B` replay** |
| `− Plastic fc1` | `0.724` (`+0.0102` / **`2.34e-3`**) | `0.803` (`−0.0204` / **`1.91e-3`**) | Stability–plasticity switch |
| `+ kWTA (0.35)` | `0.716` (`+0.0015` / `1.00`) | `0.809` (`−0.0245` / **`1.03e-11`**) | Hurts with replay; neutral overall at `0 B` |
| `− Metaplasticity` (`1.2 KiB`) | `0.715` (`+0.0022` / `1.00`) | `0.834` (`+0.0005` / `1.00`) | Neutral on top of AGMP + RMS |
| `− Trace λ` (`λ = 0`) | `0.714` (`+0.0012` / `1.00`) | `0.834` (`+0.0014` / `1.00`) | Neutral on Markovian LiDAR |
| `− TMC Init` | `0.713` (`−0.0002` / `1.00`) | `0.831` (`−0.0003` / `1.00`) | Neutral on AUROC |

### 11d. Synthetic Non-Markovian Occluded Dynamic Intersection (`40`-dim, `n=30` runs/pt)
*Joint bounds (`X1231`, `n=15`):* `MLP_Joint 0.923`, `STILL_Joint 0.923`, `GRU_Joint 0.908`.  
- **`0 B`:** `STILL (frz1)` **`0.850`** / `STILL (full)` **`0.845`** vs `MLP (Adam)` `0.815` (`+0.026, p_holm=0.105`) vs `TCN` `0.786` (`p_holm=7.64e-4`) vs `GRU` `0.755` (`p_holm=3.35e-8`).
- **`16 KiB`:** `MLP 0.875` · `STILL (frz1) 0.864` · `STILL (full) 0.852` (`p_holm=0.059` vs `MLP`, `+0.027` vs `GRU 4.53e-3`, `+0.067` vs `TCN 2.98e-4`).
- **`64 KiB`:** `MLP 0.890` · `STILL (full) 0.888` (`p_holm=0.477` tie!) · `GRU 0.850` (`p_holm=2.70e-6`) · `TCN 0.834` (`p_holm=1.49e-7`).

### 11e. Separated Inference vs. Online-Update Latency (`16 KiB` Replay, Peak RSS `608.7 MiB`)
| Architecture | CPU `infer` p50/p99 | CPU `update` p50/p99 | CUDA `infer` p50 | CUDA `update` p50 | Persistent RAM |
|---|---:|---:|---:|---:|---:|
| `MLP (SGD)` | `0.027 / 0.033 ms` | `0.543 / 0.577 ms` | `0.072 ms` | `1.215 ms` | `150,628 B` |
| `MLP (Adam)` | `0.027 / 0.030 ms` | `0.706 / 0.803 ms` | `0.074 ms` | `1.329 ms` | `419,684 B` |
| `GRU (Adam)` | `0.065 / 0.070 ms` | `1.119 / 1.308 ms` | `0.139 ms` | `1.793 ms` | `403,092 B` |
| `TCN (Adam)` | `0.113 / 0.125 ms` | `1.474 / 1.737 ms` | `0.174 ms` | `1.470 ms` | `369,796 B` |
| **`STILL`** | `0.442 / 0.489 ms` | `2.306 / 2.483 ms` | `0.991 ms` | `4.265 ms` | **`157,976 B`** |

*(Reproduce: `PYTHONPATH= .venv/bin/python still_ml/runners/run_pub_upgrade.py --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --workers 10`)*
