#!/usr/bin/env bash
# Resumable multi-seed Level-2 continual-learning benchmark (B_adapt -> C_adapt -> A_return + A_base).
# Usage: ./scripts/run_level2_full_matrix.sh "0 1 2"
set -eo pipefail
SEEDS="${1:-0 1 2}"
MAX_SEC="${2:-26}"
NUM_GOALS="${3:-4}"
REPO="/home/akszayan/STILL_ws"
CKPT="${REPO}/results/checkpoints"
mkdir -p "${CKPT}"

VARS=("B1_Nav2" "B4_GRU_replay" "B7_SNN_rep_only" "B8a_SNN_gate_only")

for S in ${SEEDS}; do
  echo "================ SEED ${S} ================"
  for V in "${VARS[@]}"; do
    if [ "${V}" = "B1_Nav2" ]; then
      "${REPO}/scripts/run_level2_stage.sh" A_base   A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
      "${REPO}/scripts/run_level2_stage.sh" B_adapt  B "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
      "${REPO}/scripts/run_level2_stage.sh" C_adapt  C "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
      "${REPO}/scripts/run_level2_stage.sh" A_return A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
    else
      CB="${CKPT}/${V}_s${S}_afterB.pt"
      CC="${CKPT}/${V}_s${S}_afterC.pt"
      # 1. Baseline frozen eval on Env A (before online shifts)
      "${REPO}/scripts/run_level2_stage.sh" A_base   A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 1
      # 2. Online adapt on Env B (3 dynamic movers) -> save afterB checkpoint
      "${REPO}/scripts/run_level2_stage.sh" B_adapt  B "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "${CB}" 0
      # 3. Continue online adapt on Env C (6 movers + noise/dropouts) -> save afterC checkpoint
      "${REPO}/scripts/run_level2_stage.sh" C_adapt  C "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "${CB}" "${CC}" 0
      # 4. Frozen return probe on Env A (measures closed-loop embodied catastrophic forgetting!)
      "${REPO}/scripts/run_level2_stage.sh" A_return A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "${CC}" "" 1
    fi
  done
done

PYTHONPATH= "${REPO}/.venv/bin/python" "${REPO}/scripts/analyze_level2_bench.py"
