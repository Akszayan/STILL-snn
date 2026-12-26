#!/usr/bin/env bash
# Evaluate B4_MLP_replay (MLP + Adam + ER, 256 KiB) in Gazebo Sim 8 under exact Level-2 v2 conditions.
set -eo pipefail
SEEDS="${1:-0 1 2}"
MAX_SEC="${2:-45}"
NUM_GOALS="${3:-4}"
REPO="/home/akszayan/STILL_ws"
CKPT="${REPO}/results/checkpoints_v2"
mkdir -p "${CKPT}"
V="B4_MLP_replay"

for S in ${SEEDS}; do
  echo "================ LEVEL-2 V2 ${V} SEED ${S} ================"
  CB="${CKPT}/${V}_s${S}_afterB.pt"
  CC="${CKPT}/${V}_s${S}_afterC.pt"
  "${REPO}/scripts/run_level2_v2_stage.sh" A_base   A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "" 1
  "${REPO}/scripts/run_level2_v2_stage.sh" B_adapt  B "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "" "${CB}" 0
  "${REPO}/scripts/run_level2_v2_stage.sh" C_adapt  C "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "${CB}" "${CC}" 0
  "${REPO}/scripts/run_level2_v2_stage.sh" A_return A "${V}" "${S}" "${MAX_SEC}" "${NUM_GOALS}" "${CC}" "" 1
done
echo "ALL ${V} SEEDS COMPLETED!"
