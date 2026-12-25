#!/usr/bin/env bash
# Upgraded Level-2 v2 multi-seed benchmark (A_base -> B_adapt -> C_adapt -> A_return, 45s timeout).
# Compares B1_Nav2, B3_GRU_no_replay, B4_GRU_replay, V2_no_replay, V2_full_256k, V2_full_1M.
set -eo pipefail
SEEDS="${1:-0 1 2}"
MAX_SEC="${2:-45}"
NUM_GOALS="${3:-4}"
REPO="/home/akszayan/STILL_ws"
CKPT="${REPO}/results/checkpoints_v2"
mkdir -p "${CKPT}"

VARS=("B1_Nav2" "B3_GRU_no_replay" "B4_GRU_replay" "V2_no_replay" "V2_full_256k" "V2_full_1M")

for S in ${SEEDS}; do
  echo "================ LEVEL-2 V2 SEED ${S} ================"
  for V in "${VARS[@]}"; do
    if [ "${V}" = "B1_Nav2" ]; then
      "${REPO}/scripts/run_level2_v2_stage.sh" A_base   A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
      "${REPO}/scripts/run_level2_v2_stage.sh" B_adapt  B "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
      "${REPO}/scripts/run_level2_v2_stage.sh" C_adapt  C "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
      "${REPO}/scripts/run_level2_v2_stage.sh" A_return A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 0
    else
      CB="${CKPT}/${V}_s${S}_afterB.pt"
      CC="${CKPT}/${V}_s${S}_afterC.pt"
      "${REPO}/scripts/run_level2_v2_stage.sh" A_base   A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 1
      "${REPO}/scripts/run_level2_v2_stage.sh" B_adapt  B "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "${CB}" 0
      "${REPO}/scripts/run_level2_v2_stage.sh" C_adapt  C "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "${CB}" "${CC}" 0
      "${REPO}/scripts/run_level2_v2_stage.sh" A_return A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "${CC}" "" 1
    fi
  done
done
echo "ALL REQUESTED LEVEL-2 V2 SEEDS COMPLETED!"
