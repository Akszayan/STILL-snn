#!/usr/bin/env bash
# Run one Level-2 closed-loop Nav2 MPPI evaluation live inside the Gazebo UI.
# Usage: ./scripts/run_level2_ui.sh <env:B|C> <variant:B1_Nav2|B4_GRU_replay|B7_SNN_rep_only|B8a_SNN_gate_only|B8_STILL_loss> [max_sec] [seed]
set -eo pipefail
ENV_KEY="${1:?env required}"
VARIANT="${2:?variant required}"
MAX_SEC="${3:-22}"
SEED="${4:-0}"
OUT_SUBDIR="${5:-level2}"

REPO="/home/akszayan/STILL_ws"
OUT_DIR="${REPO}/results/${OUT_SUBDIR}"
mkdir -p "${OUT_DIR}"
SOCK="/tmp/still_worker.sock"
rm -f "${SOCK}"

WPID=""
LPID=""
cleanup() {
  if [ -n "${WPID}" ]; then
    kill -TERM "${WPID}" 2>/dev/null || true
    wait "${WPID}" 2>/dev/null || true
  fi
  if [ -n "${LPID}" ]; then
    kill -INT "${LPID}" 2>/dev/null || true
    sleep 1
    kill -TERM "${LPID}" 2>/dev/null || true
    wait "${LPID}" 2>/dev/null || true
  fi
  pkill -9 -f "[g]z sim" 2>/dev/null || true
  pkill -9 -f "[r]os_gz_bridge|[p]arameter_bridge" 2>/dev/null || true
  pkill -9 -f "[f]eature_node|[o]bstacle_controller|[r]isk_bridge" 2>/dev/null || true
  rm -f "${SOCK}"
  sleep 2
}
trap cleanup EXIT

# Pre-clean any stray sim nodes so /clock never jumps backward
pkill -9 -f "[g]z sim" 2>/dev/null || true
pkill -9 -f "[p]arameter_bridge" 2>/dev/null || true
sleep 1

# Start isolated .venv ML worker if not B1 classical baseline
if [ "${VARIANT}" != "B1_Nav2" ]; then
  PYTHONPATH= "${REPO}/.venv/bin/python" "${REPO}/still_ml/runners/live_worker.py" \
    --variant "${VARIANT}" \
    --socket-path "${SOCK}" \
    --seed "${SEED}" \
    --stats-out "${OUT_DIR}/${ENV_KEY}_${VARIANT}_worker.json" \
    > "/tmp/still_worker_${VARIANT}.log" 2>&1 &
  WPID=$!
  for _ in $(seq 1 40); do
    if [ -S "${SOCK}" ]; then
      break
    fi
    sleep 0.5
  done
  if [ ! -S "${SOCK}" ]; then
    echo "ERROR: Worker socket ${SOCK} did not come up!" >&2
    cat "/tmp/still_worker_${VARIANT}.log" >&2 || true
    exit 1
  fi
fi

source /opt/ros/jazzy/setup.bash
source "${REPO}/install/setup.bash"
set -u

ros2 launch still_bringup still_sim.launch.py \
  env:="${ENV_KEY}" gui:=true enable_nav:=true enable_risk_bridge:=true \
  > "/tmp/still_l2_${ENV_KEY}_${VARIANT}.log" 2>&1 &
LPID=$!

READY=0
for _ in $(seq 1 45); do
  if grep -q "Managed nodes are active" "/tmp/still_l2_${ENV_KEY}_${VARIANT}.log" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 1
done
if [ "${READY}" -ne 1 ]; then
  echo "ERROR: Nav2 did not reach 'Managed nodes are active' within 45s for ${ENV_KEY}/${VARIANT}" >&2
  tail -n 20 "/tmp/still_l2_${ENV_KEY}_${VARIANT}.log" >&2 || true
  exit 1
fi
sleep 5

timeout 180 python3 "${REPO}/scripts/run_level2_eval.py" \
  --env "${ENV_KEY}" \
  --label "${VARIANT}" \
  --max-sec "${MAX_SEC}" \
  --out "${OUT_DIR}/${ENV_KEY}_${VARIANT}_nav.json"
