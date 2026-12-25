#!/usr/bin/env bash
# Upgraded Level-2 v2 benchmark stage runner (real physics, primitive collisions, AMCL, map_server, footprint, real bumper).
# Usage: ./scripts/run_level2_v2_stage.sh <stage> <env> <variant> <seed> [max_sec] [num_goals] [load_ckpt] [save_ckpt] [freeze:0|1]
set -eo pipefail
STAGE="${1:?stage required}"
ENV_KEY="${2:?env required}"
VARIANT="${3:?variant required}"
SEED="${4:-0}"
MAX_SEC="${5:-45}"
NUM_GOALS="${6:-4}"
LOAD_CKPT="${7:-}"
SAVE_CKPT="${8:-}"
FREEZE="${9:-0}"

REPO="/home/akszayan/STILL_ws"
OUT_DIR="${REPO}/results/level2_v2"
CKPT_DIR="${REPO}/results/checkpoints_v2"
mkdir -p "${OUT_DIR}" "${CKPT_DIR}"

NAV_JSON="${OUT_DIR}/${STAGE}_${ENV_KEY}_${VARIANT}_s${SEED}_nav.json"
WRK_JSON="${OUT_DIR}/${STAGE}_${ENV_KEY}_${VARIANT}_s${SEED}_worker.json"
SIM_LOG="/tmp/still_l2v2_${STAGE}_${ENV_KEY}_${VARIANT}_s${SEED}.log"
WRK_LOG="/tmp/still_l2v2w_${STAGE}_${ENV_KEY}_${VARIANT}_s${SEED}.log"
SOCK="/tmp/still_worker.sock"

if [ -f "${NAV_JSON}" ]; then
  VALID=$(python3 -c "
import json
d = json.load(open('${NAV_JSON}'))
s = d.get('summary', {})
ok = s.get('num_rejected', 99) == 0 and d.get('tf_jumps', 0) == 0 and len(d.get('episodes', [])) >= ${NUM_GOALS}
print('1' if ok else '0')
" 2>/dev/null || echo "0")
  if [ "${VALID}" = "1" ]; then
    echo "[SKIP] Clean cached result exists: ${NAV_JSON}"
    exit 0
  fi
fi

hard_clean() {
  pkill -9 -f "gz sim" 2>/dev/null || true
  pkill -9 -f "parameter_bridge|feature_node|obstacle_controller|risk_bridge" 2>/dev/null || true
  pkill -9 -f "controller_server|bt_navigator|planner_server|behavior_server|collision_monitor|map_server|nav2_amcl/amcl|lifecycle_manager" 2>/dev/null || true
  rm -f "${SOCK}"
  sleep 2
}

source /opt/ros/jazzy/setup.bash
source "${REPO}/install/setup.bash"

run_once() {
  local WPID=""
  local LPID=""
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
    hard_clean
  }
  trap cleanup RETURN
  hard_clean

  if [ "${VARIANT}" != "B1_Nav2" ]; then
    local W_ARGS=(
      --variant "${VARIANT}"
      --socket-path "${SOCK}"
      --ep-dir "${REPO}/results/episodes_v2"
      --seed "${SEED}"
      --pos-weight 1.5
      --stats-out "${WRK_JSON}"
    )
    [ -n "${LOAD_CKPT}" ] && W_ARGS+=(--load-ckpt "${LOAD_CKPT}")
    [ -n "${SAVE_CKPT}" ] && W_ARGS+=(--save-ckpt "${SAVE_CKPT}")
    [ "${FREEZE}" = "1" ] && W_ARGS+=(--freeze)
    PYTHONPATH= "${REPO}/.venv/bin/python" "${REPO}/still_ml/runners/live_worker.py" \
      "${W_ARGS[@]}" > "${WRK_LOG}" 2>&1 &
    WPID=$!
    for _ in $(seq 1 40); do
      [ -S "${SOCK}" ] && break
      sleep 0.5
    done
    if [ ! -S "${SOCK}" ]; then
      echo "ERROR: Worker socket missing for ${STAGE}/${VARIANT}/s${SEED}" >&2
      cat "${WRK_LOG}" >&2 || true
      return 1
    fi
  fi

  ros2 launch still_bringup still_sim.launch.py \
    env:="${ENV_KEY}" gui:=true enable_nav:=true use_amcl:=true enable_risk_bridge:=true \
    > "${SIM_LOG}" 2>&1 &
  LPID=$!

  local READY=0
  for _ in $(seq 1 85); do
    CNT=$(grep -c "Managed nodes are active" "${SIM_LOG}" 2>/dev/null || true)
    if [ "${CNT:-0}" -ge 2 ]; then
      READY=1
      break
    fi
    sleep 1
  done
  if [ "${READY}" -ne 1 ]; then
    echo "ERROR: Localization/Nav2 failed to activate within 85s for ${STAGE}/${ENV_KEY}/${VARIANT}/s${SEED}" >&2
    return 1
  fi
  sleep 3

  timeout 300 python3 "${REPO}/scripts/run_level2_trial.py" \
    --env "${ENV_KEY}" \
    --label "${VARIANT}" \
    --seed "${SEED}" \
    --max-sec "${MAX_SEC}" \
    --num-goals "${NUM_GOALS}" \
    --socket-path "${SOCK}" \
    --out "${NAV_JSON}"

  local TFJ
  TFJ=$(grep -c "Detected jump back in time" "${SIM_LOG}" 2>/dev/null || true)
  TFJ="${TFJ:-0}"
  local REJ
  REJ=$(python3 -c "
import json
p = '${NAV_JSON}'
d = json.load(open(p))
d['stage'] = '${STAGE}'
d['tf_jumps'] = int('${TFJ}')
json.dump(d, open(p, 'w'), indent=2)
print(int(d['summary']['num_rejected']))
")
  python3 -c "
import json
d = json.load(open('${NAV_JSON}'))
s = d['summary']
print(f'[AUDIT] ${NAV_JSON} | tf_jumps=${TFJ} | rej={s[\"num_rejected\"]} | succ={s[\"success_rate\"]*100:.1f}% | SPL={s[\"mean_spl\"]:.3f} | col={s[\"total_collisions\"]} | near={s[\"total_near_misses\"]}')
"
  if [ "${VARIANT}" != "B1_Nav2" ]; then
    sleep 1
    if [ -n "${WPID}" ]; then
      kill -TERM "${WPID}" 2>/dev/null || true
      wait "${WPID}" 2>/dev/null || true
      WPID=""
    fi
    local NP
    NP=$(python3 -c "import json; print(json.load(open('${WRK_JSON}')).get('num_predictions', 0))" 2>/dev/null || echo "0")
    if [ "${NP}" -le 0 ]; then
      echo "ERROR: Worker ${VARIANT} recorded num_predictions=${NP}!" >&2
      rm -f "${NAV_JSON}"
      return 1
    fi
    echo "[AUDIT] Worker ${VARIANT} verified: num_predictions=${NP}"
  fi
  if [ "${TFJ}" -gt 0 ] || [ "${REJ}" -gt 0 ]; then
    echo "WARN: tf_jumps=${TFJ} or rejected=${REJ} — retrying!" >&2
    rm -f "${NAV_JSON}"
    return 1
  fi
  return 0
}

for ATTEMPT in 1 2; do
  echo ">>> [${STAGE}] Env=${ENV_KEY} Variant=${VARIANT} Seed=${SEED} (attempt ${ATTEMPT}/2)"
  if run_once; then
    exit 0
  fi
done
echo "FATAL: ${STAGE}/${ENV_KEY}/${VARIANT}/s${SEED} failed both attempts." >&2
exit 1
