#!/usr/bin/env bash
# Launch Gazebo UI + Nav2 MPPI for one environment, collect compact .npz episodes, and exit cleanly.
# Usage: ./scripts/collect_env_ui.sh A 2 20 101
set -eo pipefail
ENV_KEY="${1:?Usage: collect_env_ui.sh <A|B|C|U> [cycles] [max_sec] [seed]}"
CYCLES="${2:-2}"
MAX_SEC="${3:-20}"
SEED="${4:-0}"

source /opt/ros/jazzy/setup.bash
source /home/akszayan/STILL_ws/install/setup.bash
set -u

ros2 launch still_bringup still_sim.launch.py \
  env:="${ENV_KEY}" gui:=true enable_nav:=true enable_risk_bridge:=true \
  > "/tmp/still_sim_${ENV_KEY}.log" 2>&1 &
LPID=$!

cleanup() {
  kill "${LPID}" 2>/dev/null || true
  wait "${LPID}" 2>/dev/null || true
  pkill -f "[g]z sim" 2>/dev/null || true
  sleep 1
}
trap cleanup EXIT

# Wait until Nav2 reports managed nodes active (max 40s), then let TF & costmap settle
for _ in $(seq 1 40); do
  if grep -q "Managed nodes are active" "/tmp/still_sim_${ENV_KEY}.log" 2>/dev/null; then
    break
  fi
  sleep 1
done
sleep 5

python3 /home/akszayan/STILL_ws/scripts/collect_episodes.py \
  --env "${ENV_KEY}" --cycles "${CYCLES}" --max-sec "${MAX_SEC}" --seed "${SEED}"
