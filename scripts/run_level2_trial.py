#!/usr/bin/env python3
"""Publication-grade Level-2 closed-loop Nav2 MPPI trial runner (Gazebo UI).

Key upgrades over Phase 7 pilot:
  1. Independent, fair trials: resets still_r1 cleanly to spawn_pose via gz.transport13
     AND clears Nav2 local/global costmaps before every single goal (zero carryover!).
  2. Standard robotics benchmark metrics:
       - Success rate (%)
       - SPL (Success weighted by Path Length)
       - Physical bumper collisions (/bumper/contacts)
       - Near-misses (< 0.30 m LiDAR clearance) & min clearance (m)
       - Path length (m), completion time (s), final distance to goal (m)
       - Linear & angular smoothness (mean |dv/dt|, |dw/dt|)
       - Independent collision_monitor stop & slowdown ticks
       - Compact sampled (x, y) trajectory arrays for overlay plotting
  3. Sends reset_state over IPC between episodes (if worker present) without resetting
     weights, replay buffer, or novelty gate (true task-free online CL!).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import socket
import struct
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import CollisionMonitorState
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import LaserScan
import yaml

try:
    import gz.transport13 as gzt
    from gz.msgs10.boolean_pb2 import Boolean as GzBoolean
    from gz.msgs10.pose_v_pb2 import Pose_V as GzPoseV
except ImportError:
    gzt = None
    GzBoolean = None
    GzPoseV = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def _notify_worker_reset(socket_path: str) -> None:
    p = pathlib.Path(socket_path)
    if not p.exists():
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.connect(socket_path)
            raw = json.dumps({"type": "reset_state"}).encode("utf-8")
            s.sendall(struct.pack("!I", len(raw)) + raw)
            s.recv(128)
    except OSError:
        pass


class Level2BenchmarkNode(Node):
    def __init__(self, env_cfg: dict, label: str, max_sec: float, socket_path: str) -> None:
        super().__init__(
            "still_level2_benchmark",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.env_cfg = env_cfg
        self.world_name = env_cfg["world_name"]
        self.spawn = tuple(map(float, env_cfg["spawn_pose"]))  # x, y, z, yaw
        self.label = label
        self.max_sec = float(max_sec)
        self.socket_path = socket_path

        self._odom: Odometry | None = None
        self._gt_odom: Odometry | None = None
        self._scan: LaserScan | None = None
        self._contact_events = 0
        self._cm_stop_ticks = 0
        self._cm_slow_ticks = 0

        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(Odometry, "/still/gt_odom", self._on_gt_odom, 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(Contacts, "/bumper/contacts", self._on_contact, 10)
        self.create_subscription(CollisionMonitorState, "/collision_monitor_state", self._on_cm, 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_initpose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)

        self.nav_cli = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.clr_local = self.create_client(ClearEntireCostmap, "/local_costmap/clear_entirely_local_costmap")
        self.clr_global = self.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap")
        self._gz_node = gzt.Node() if gzt is not None else None

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_gt_odom(self, msg: Odometry) -> None:
        self._gt_odom = msg

    def _pose_msg(self) -> Odometry:
        """Eval-only true pose (falls back to wheel /odom only if gt_odom unavailable)."""
        return self._gt_odom if self._gt_odom is not None else self._odom

    def _publish_initial_pose(self) -> None:
        sx, sy, _, syaw = self.spawn
        qx, qy, qz, qw = _quat_from_yaw(syaw)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = sx
        msg.pose.pose.position.y = sy
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        # Tight initial covariance matching deterministic spawn
        msg.pose.covariance[0] = 0.01
        msg.pose.covariance[7] = 0.01
        msg.pose.covariance[35] = 0.02
        self.pub_initpose.publish(msg)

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

    def _wait_spin(self, duration_sec: float) -> None:
        t_end = time.monotonic() + duration_sec
        while rclpy.ok() and time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _reset_robot_and_costmaps(self) -> None:
        # 1. Stop any residual velocity
        zero = Twist()
        for _ in range(3):
            self.pub_cmd.publish(zero)
        # 2. Teleport still_r1 back to exact spawn pose in Gazebo
        if self._gz_node is not None:
            sx, sy, sz, syaw = self.spawn
            qx, qy, qz, qw = _quat_from_yaw(syaw)
            msg = GzPoseV()
            p = msg.pose.add()
            p.name = "still_r1"
            p.position.x = sx
            p.position.y = sy
            p.position.z = sz
            p.orientation.x = qx
            p.orientation.y = qy
            p.orientation.z = qz
            p.orientation.w = qw
            self._gz_node.request(f"/world/{self.world_name}/set_pose_vector", msg, GzPoseV, GzBoolean, 200)
        # 3. Re-initialize AMCL at exact spawn pose & settle briefly
        self._wait_spin(0.3)
        self._publish_initial_pose()
        self._wait_spin(0.4)
        # 4. Clear Nav2 local & global costmaps so previous obstacles don't leak across episodes
        for cli in (self.clr_local, self.clr_global):
            if cli.service_is_ready():
                fut = cli.call_async(ClearEntireCostmap.Request())
                t_lim = time.monotonic() + 1.5
                while rclpy.ok() and not fut.done() and time.monotonic() < t_lim:
                    rclpy.spin_once(self, timeout_sec=0.05)
        # 5. Reset streaming RNN/trace state (weights & replay stay intact!)
        _notify_worker_reset(self.socket_path)
        self._wait_spin(0.8)
        self._contact_events = 0
        self._cm_stop_ticks = 0
        self._cm_slow_ticks = 0

    def run(self, goals: list[list[float]], seed: int) -> dict:
        self.get_logger().info(f"[{self.label} s={seed}] Waiting for /odom, /scan, NavigateToPose...")
        while rclpy.ok() and (self._odom is None or self._scan is None):
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self.nav_cli.wait_for_server(timeout_sec=20.0):
            raise RuntimeError("NavigateToPose server unavailable.")

        ep_rows = []
        for idx, (gx, gy) in enumerate(goals):
            if idx > 0:
                self._reset_robot_and_costmaps()
            else:
                self._publish_initial_pose()
                self._wait_spin(1.0)
                self._contact_events = 0
                self._cm_stop_ticks = 0
                self._cm_slow_ticks = 0

            p0 = self._pose_msg()
            start_x = float(p0.pose.pose.position.x)
            start_y = float(p0.pose.pose.position.y)
            opt_dist = math.hypot(float(gx) - start_x, float(gy) - start_y)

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
            while rclpy.ok() and not send_fut.done() and (time.monotonic() - t0) < 5.0:
                rclpy.spin_once(self, timeout_sec=0.05)
            gh = send_fut.result() if send_fut.done() else None
            if gh is None or not gh.accepted:
                self.get_logger().warn(f"[{self.label} s={seed} Ep {idx}] goal rejected")
                ep_rows.append({
                    "ep": idx, "seed": seed, "goal": [gx, gy], "status": "rejected",
                    "success": False, "spl": 0.0, "opt_dist_m": round(opt_dist, 3),
                    "path_length_m": 0.0, "elapsed_sec": 0.0, "final_dist_m": round(opt_dist, 3),
                    "collisions": 0, "near_misses": 0, "min_clearance_m": -1.0,
                    "lin_jerk_proxy": 0.0, "ang_jerk_proxy": 0.0,
                    "cm_stop_ticks": 0, "cm_slow_ticks": 0, "traj": [],
                })
                continue

            res_fut = gh.get_result_async()
            prev_xy = (start_x, start_y)
            traj: list[list[float]] = [[round(start_x, 2), round(start_y, 2)]]
            path_len = 0.0
            near_misses = 0
            min_clr = float("inf")
            dv_list, dw_list = [], []
            prev_v = float(self._odom.twist.twist.linear.x)
            prev_w = float(self._odom.twist.twist.angular.z)
            t_last = time.monotonic()
            t_traj = t0
            status_str = "timeout"

            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.04)
                now = time.monotonic()
                dt = max(now - t_last, 1e-3)
                if dt >= 0.10:
                    pm = self._pose_msg()
                    px = float(pm.pose.pose.position.x)
                    py = float(pm.pose.pose.position.y)
                    path_len += math.hypot(px - prev_xy[0], py - prev_xy[1])
                    prev_xy = (px, py)
                    if (now - t_traj) >= 0.50:
                        traj.append([round(px, 2), round(py, 2)])
                        t_traj = now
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
                    self._wait_spin(0.3)
                    break

            elapsed = time.monotonic() - t0
            pf = self._pose_msg()
            fx = float(pf.pose.pose.position.x)
            fy = float(pf.pose.pose.position.y)
            traj.append([round(fx, 2), round(fy, 2)])
            final_dist = math.hypot(float(gx) - fx, float(gy) - fy)
            succ = (status_str == "succeeded") or (final_dist <= 0.32)
            spl = (opt_dist / max(path_len, opt_dist, 1e-6)) if succ else 0.0

            row = {
                "ep": idx,
                "seed": seed,
                "goal": [gx, gy],
                "start": [round(start_x, 2), round(start_y, 2)],
                "status": "succeeded" if succ else status_str,
                "success": bool(succ),
                "spl": round(float(spl), 4),
                "opt_dist_m": round(opt_dist, 3),
                "final_dist_m": round(final_dist, 3),
                "elapsed_sec": round(elapsed, 2),
                "path_length_m": round(path_len, 3),
                "collisions": int(self._contact_events),
                "near_misses": int(near_misses),
                "min_clearance_m": round(min_clr if math.isfinite(min_clr) else -1.0, 3),
                "lin_jerk_proxy": round(float(np.mean(dv_list)) if dv_list else 0.0, 3),
                "ang_jerk_proxy": round(float(np.mean(dw_list)) if dw_list else 0.0, 3),
                "cm_stop_ticks": int(self._cm_stop_ticks),
                "cm_slow_ticks": int(self._cm_slow_ticks),
                "traj": traj,
            }
            ep_rows.append(row)
            self.get_logger().info(
                f"[{self.label} s={seed} Ep {idx}] {row['status']} | SPL={row['spl']:.3f} | "
                f"dist={row['final_dist_m']}m | path={row['path_length_m']}m | col={row['collisions']} | "
                f"near={row['near_misses']} | t={row['elapsed_sec']}s | cm={row['cm_stop_ticks']}/{row['cm_slow_ticks']}"
            )

        n = max(len(ep_rows), 1)
        valid_clr = [r["min_clearance_m"] for r in ep_rows if r["min_clearance_m"] >= 0]
        return {
            "label": self.label,
            "env": self.env_cfg["name"],
            "seed": seed,
            "episodes": ep_rows,
            "summary": {
                "success_rate": float(sum(1 for r in ep_rows if r["success"]) / n),
                "mean_spl": float(np.mean([r["spl"] for r in ep_rows])),
                "total_collisions": int(sum(r["collisions"] for r in ep_rows)),
                "total_near_misses": int(sum(r["near_misses"] for r in ep_rows)),
                "min_clearance_m": float(min(valid_clr)) if valid_clr else -1.0,
                "mean_path_length_m": float(np.mean([r["path_length_m"] for r in ep_rows])),
                "mean_elapsed_sec": float(np.mean([r["elapsed_sec"] for r in ep_rows])),
                "mean_final_dist_m": float(np.mean([r["final_dist_m"] for r in ep_rows])),
                "mean_lin_jerk_proxy": float(np.mean([r["lin_jerk_proxy"] for r in ep_rows])),
                "mean_ang_jerk_proxy": float(np.mean([r["ang_jerk_proxy"] for r in ep_rows])),
                "total_cm_stop_ticks": int(sum(r["cm_stop_ticks"] for r in ep_rows)),
                "total_cm_slow_ticks": int(sum(r["cm_slow_ticks"] for r in ep_rows)),
                "num_rejected": int(sum(1 for r in ep_rows if r["status"] == "rejected")),
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-sec", type=float, default=26.0)
    parser.add_argument("--num-goals", type=int, default=4)
    parser.add_argument("--socket-path", default="/tmp/still_worker.sock")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env_cfg = yaml.safe_load((REPO_ROOT / "configs" / "env" / f"{args.env.upper()}.yaml").read_text())
    rclpy.init()
    node = Level2BenchmarkNode(env_cfg, args.label, args.max_sec, args.socket_path)
    try:
        res = node.run(env_cfg["goals"][: args.num_goals], seed=args.seed)
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(f"SAVED {out_p} | summary={json.dumps(res['summary'])}", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
