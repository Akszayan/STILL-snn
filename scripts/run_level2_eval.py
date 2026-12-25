#!/usr/bin/env python3
"""Level-2 Closed-Loop Nav2 MPPI Evaluator (runs inside system Python 3.12 + Gazebo UI).

Sends an identical sequence of NavigateToPose goals inside a running Gazebo UI world
and records closed-loop robotics metrics:
  - Goal success rate
  - Physical bumper collisions (/bumper/contacts)
  - Near-misses (< 0.30 m LiDAR clearance)
  - Total path length (m) & completion time (s)
  - Velocity smoothness (mean |dv/dt|, |dw/dt|)
  - Independent collision_monitor intervention count (slowdown / stop)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import CollisionMonitorState
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import LaserScan
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class Level2Evaluator(Node):
    def __init__(self, env_cfg: dict, label: str, max_sec: float) -> None:
        super().__init__(
            "still_level2_eval",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.env_cfg = env_cfg
        self.label = label
        self.max_sec = float(max_sec)

        self._odom: Odometry | None = None
        self._scan: LaserScan | None = None
        self._contact_events = 0
        self._cm_stop_ticks = 0
        self._cm_slow_ticks = 0

        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(Contacts, "/bumper/contacts", self._on_contact, 10)
        self.create_subscription(CollisionMonitorState, "/collision_monitor_state", self._on_cm, 10)
        self.nav_cli = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_scan(self, msg: LaserScan) -> None:
        self._scan = msg

    def _on_contact(self, msg: Contacts) -> None:
        if len(msg.contacts) > 0:
            self._contact_events += 1

    def _on_cm(self, msg: CollisionMonitorState) -> None:
        if msg.action_type == CollisionMonitorState.STOP:
            self._cm_stop_ticks += 1
        elif msg.action_type == CollisionMonitorState.SLOWDOWN:
            self._cm_slow_ticks += 1

    def run(self, goals: list[list[float]]) -> dict:
        self.get_logger().info(f"[{self.label}] Waiting for /odom, /scan, NavigateToPose...")
        while rclpy.ok() and (self._odom is None or self._scan is None):
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info(f"[{self.label}] Got /odom & /scan; waiting for NavigateToPose...")
        if not self.nav_cli.wait_for_server(timeout_sec=15.0):
            raise RuntimeError("NavigateToPose server unavailable.")
        self.get_logger().info(f"[{self.label}] Starting {len(goals)} closed-loop goals.")

        ep_rows = []
        for idx, (gx, gy) in enumerate(goals):
            self._contact_events = 0
            self._cm_stop_ticks = 0
            self._cm_slow_ticks = 0

            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.pose.position.x = float(gx)
            pose.pose.position.y = float(gy)
            pose.pose.orientation.w = 1.0

            gm = NavigateToPose.Goal()
            gm.pose = pose
            send_fut = self.nav_cli.send_goal_async(gm)
            t0 = time.monotonic()
            while rclpy.ok() and not send_fut.done():
                rclpy.spin_once(self, timeout_sec=0.05)
            gh = send_fut.result()
            if gh is None or not gh.accepted:
                ep_rows.append({"goal": [gx, gy], "status": "rejected", "success": False})
                continue

            res_fut = gh.get_result_async()
            prev_xy = (self._odom.pose.pose.position.x, self._odom.pose.pose.position.y)
            path_len = 0.0
            near_misses = 0
            min_clr = float("inf")
            dv_list, dw_list = [], []
            prev_v = float(self._odom.twist.twist.linear.x)
            prev_w = float(self._odom.twist.twist.angular.z)
            t_last = time.monotonic()
            status_str = "timeout"

            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.05)
                now = time.monotonic()
                dt = max(now - t_last, 1e-3)
                if dt >= 0.10:
                    px, py = self._odom.pose.pose.position.x, self._odom.pose.pose.position.y
                    path_len += math.hypot(px - prev_xy[0], py - prev_xy[1])
                    prev_xy = (px, py)
                    v = float(self._odom.twist.twist.linear.x)
                    w = float(self._odom.twist.twist.angular.z)
                    dv_list.append(abs(v - prev_v) / dt)
                    dw_list.append(abs(w - prev_w) / dt)
                    prev_v, prev_w = v, w
                    arr = np.asarray(self._scan.ranges, dtype=np.float32)
                    arr = arr[np.isfinite(arr) & (arr >= 0.16)]
                    if arr.size > 0:
                        mc = float(arr.min())
                        min_clr = min(min_clr, mc)
                        if mc < 0.30:
                            near_misses += 1
                    t_last = now

                if res_fut.done():
                    st = res_fut.result().status
                    status_str = "succeeded" if st == GoalStatus.STATUS_SUCCEEDED else f"status_{st}"
                    break
                if (now - t0) >= self.max_sec:
                    gh.cancel_goal_async()
                    break

            elapsed = time.monotonic() - t0
            dist_to_goal = math.hypot(gx - self._odom.pose.pose.position.x, gy - self._odom.pose.pose.position.y)
            row = {
                "ep": idx,
                "goal": [gx, gy],
                "status": status_str,
                "success": status_str == "succeeded",
                "final_dist_m": round(dist_to_goal, 3),
                "elapsed_sec": round(elapsed, 2),
                "path_length_m": round(path_len, 3),
                "collisions": int(self._contact_events),
                "near_misses": int(near_misses),
                "min_clearance_m": round(min_clr if math.isfinite(min_clr) else -1.0, 3),
                "lin_jerk_proxy": round(float(np.mean(dv_list)) if dv_list else 0.0, 3),
                "ang_jerk_proxy": round(float(np.mean(dw_list)) if dw_list else 0.0, 3),
                "cm_stop_ticks": int(self._cm_stop_ticks),
                "cm_slow_ticks": int(self._cm_slow_ticks),
            }
            ep_rows.append(row)
            self.get_logger().info(
                f"[{self.label} Ep {idx}] {status_str} | dist={row['final_dist_m']}m | "
                f"path={row['path_length_m']}m | col={row['collisions']} | near={row['near_misses']} | "
                f"cm_stop={row['cm_stop_ticks']} cm_slow={row['cm_slow_ticks']}"
            )

        n = max(len(ep_rows), 1)
        return {
            "label": self.label,
            "env": self.env_cfg["name"],
            "episodes": ep_rows,
            "summary": {
                "success_rate": float(sum(1 for r in ep_rows if r.get("success")) / n),
                "total_collisions": int(sum(r.get("collisions", 0) for r in ep_rows)),
                "total_near_misses": int(sum(r.get("near_misses", 0) for r in ep_rows)),
                "mean_path_length_m": float(np.mean([r.get("path_length_m", 0.0) for r in ep_rows])),
                "mean_final_dist_m": float(np.mean([r.get("final_dist_m", 0.0) for r in ep_rows])),
                "mean_lin_jerk_proxy": float(np.mean([r.get("lin_jerk_proxy", 0.0) for r in ep_rows])),
                "total_cm_stop_ticks": int(sum(r.get("cm_stop_ticks", 0) for r in ep_rows)),
                "total_cm_slow_ticks": int(sum(r.get("cm_slow_ticks", 0) for r in ep_rows)),
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--max-sec", type=float, default=22.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env_cfg = yaml.safe_load((REPO_ROOT / "configs" / "env" / f"{args.env.upper()}.yaml").read_text())
    rclpy.init()
    node = Level2Evaluator(env_cfg, args.label, args.max_sec)
    try:
        res = node.run(env_cfg["goals"][:4])
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(f"SAVED {out_p} | summary={json.dumps(res['summary'])}")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
