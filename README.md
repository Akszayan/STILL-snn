# STILL (`still-snn`)

**Spike-Timed Incremental Local Learning**  
*A Comparative Study of Spiking and Conventional Neural Networks for Continual Learning in Adaptive Mobile Robot Navigation.*

> **NeuroBench System Track:** `not reported (software-only simulation; no physical neuromorphic hardware measured).`  
> Modeled 45 nm Horowitz energy figures are **Algorithm Track** architectural ratios only.

## Architecture & Highlights
- **100% Python-first** (`rclpy`, PyTorch, `snnTorch`, NumPy, SciPy, Matplotlib) — zero custom C++ plugins.
- **Upgraded ROS 2 Jazzy + Gazebo Sim 8 Stack:** Adapted `TorQ-R1` (`src/still_description`, original untouched) with exact primitive box/cylinder collisions, DART `<surface>` friction/bounce, 2 driven wheels (`1.5 N·m`), real `DiffDrive` wheel `/odom` + `/tf`, eval-only `/still/gt_odom`, `nav2_map_server` + `nav2_amcl`, exact rectangular `footprint` (`consider_footprint: true`), polygon `collision_monitor`, verified live `/bumper/contacts` (`bumper_contact_bridge`), and RViz2 config (`src/still_bringup/rviz/still_nav.rviz`).
- **Clean Python isolation:** ROS 2 Jazzy nodes run on system Python 3.12 (`numpy 1.26.4`); ML/SNN workers run in `.venv/` (`torch 2.11.0+cu128`) over stdlib Unix domain socket IPC (`/tmp/still_worker.sock`).
- **STILL v2 SNN (`still_ml/snn/still_v2.py`):** Direct analog input, multi-timescale learnable `PLIF` (`β∈[0.50, 0.96]`), persistent streaming membrane state (`T=4`), non-spiking `V_mem` readout + `TMC` (ICML 2025), **OTTT neuron-local traces (`1,376 B`, −98.4% vs v1)**, 3-layer zero-backprop online plasticity, per-neuron RMS scaling, per-neuron metaplasticity (`TACOS`/`CLP-SNN`), and soft `AGMP` astrocyte gate.
- **Reviewer-Proof Baselines:** `GRU` (`ER`, `DER++`, `A-GEM`, `Joint`), exact-parity `MLP` (`33,632` params, `ER` & `DER++`), causal `TCN`, `STILL v1`, and `STILL v2` (`ER`, `DER++`, `no-replay`, `256 KiB → 4 MiB` memory Pareto).

## Headline Results
Full tables, errata, *NeuroBench* checklist, Holm-Bonferroni corrected Wilcoxon tests, and reliability diagrams: **[docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md)**.

- **Level-1 Tier-1 (`n=15` seeds × 3 curricula = `45` runs/model):**
  - `SNNv2_Joint` (`0.898`) > `GRU_Joint` (`0.885`)
  - **`MLP_rep_256k`** (`IQM AUROC 0.885`, `0.022 ms`) was the strongest online baseline (exploiting `ΔLiDAR` with no recurrent state mismatch!)
  - **`STILL v2` (`0.865–0.876`, zero online backprop)** decisively beat **`GRU_rep_256k` (`0.844`, `p_holm=6.11e-6`)**, **`GRU_DERpp_256k` (`0.812`, `p_holm=1.22e-10`)**, **`GRU_AGEM_256k` (`0.719`, `p_holm=5.12e-13`)**, **`TCN_rep_256k` (`0.713`, `p_holm=5.12e-13`)**, and **`STILL v1` (`0.794`, `p_holm=4.80e-11`)**.
- **Level-2 Closed-Loop Gazebo UI (`n=3` seeds, `72/72` clean stages, `288` episodes):**
  - On noisy dynamic **`Env C`**, classical `B1_Nav2` hit `83.3%` (`SPL 0.815`); **all 5 learned controllers hit `100.0%` (`SPL 0.973–0.981`)**.
  - On **`A_return`**, **`B3_GRU_no_replay`** forgot (`-8.3 pp`, `ΔSPL -0.088`, `ΔNear +37.0/ep`); **`V2_no_replay`** retained **`100.0%`** (`ΔSPL -0.008`, `ΔNear +4.7/ep`) with zero replay.
- **Fair Stress-Proof Phase Boundary (Section 10, `0 B → 256 KiB`, `n=45` runs/pt):**
  - At **`0 B` replay**, **STILL v2 decisively beats `MLP`, `GRU`, and `TCN`** — `76`-dim: `V2_frz1 0.724` / `V2_full 0.713` vs `MLP 0.684` (`p_holm ≤ 7.17e-8`, **2× less forgetting**, Brier `0.093–0.103` vs `0.165`); `40`-dim (no `ΔLiDAR`): `V2_frz1 0.731` vs `MLP 0.676` (`p_holm=1.14e-12`).
  - From **`4–32 KiB` (`0.2%–1.5%` replay)**, zero-backprop `SNNv2_full` **statistically ties full-backprop `MLP + ER`** (`p_holm=1.00`, lower Brier at `8K–32K`) while beating `GRU` (`p_holm ≤ 1.61e-7`). Only at `≥ 64 KiB` (`3%–12%` of the entire dataset) does `MLP + ER` pull ahead (`0.871–0.886` vs `0.859–0.865`).
  - Soft **`kWTA 0.35`** boosts `0 B` `ABCA` (`0.716 → 0.733`, non-overlapping 95% CIs).

## Quick Reproduction
```bash
# 1. Unit tests (15/15 passing)
PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v

# 2. Worlds, 1:1 occupancy maps, and ROS 2 build
.venv/bin/python scripts/generate_worlds.py
source /opt/ros/jazzy/setup.bash && colcon build --symlink-install

# 3. Tier-1 n=15 benchmark (DER++, A-GEM, MLP, TCN, Joint, NeuroBench, rliable, reliability)
PYTHONPATH= .venv/bin/python still_ml/runners/run_tier1_bench.py \
  --ep-dir results/episodes_v2 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 --workers 10

# 4. Level-2 v2 closed-loop Gazebo UI benchmark (resumable & audited)
PYTHONUNBUFFERED=1 ./scripts/run_level2_v2_matrix.sh "0 1 2" 45 4
PYTHONPATH= .venv/bin/python scripts/analyze_level2_v2.py
```

Key figures: `results/stress_phase_diagram.png`, `results/stress_kwta_sparse.png`, `results/level1_v2_pareto.png`, `results/level1_v2_ablation.png`, `results/tier1_iqm_all14.png`, `results/tier1_rliable_profiles.png`, `results/tier1_calibration_reliability.png`, `results/level2_v2_metrics.png`, `results/level2_v2_trajectories.png`.
