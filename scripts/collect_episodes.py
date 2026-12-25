#!/usr/bin/env python3
"""Collect compact shared Level-1 episodes from a running Gazebo UI + Nav2 MPPI sim.

Drives the robot across the goal list in configs/env/<ENV>.yaml using Nav2's
NavigateToPose action, records synchronized (x_t [76], y_t [36]) delayed
self-supervised pairs + lightweight diagnostics into results/episodes/<ENV>.npz.

ZERO oracle obstacle poses are written into x_t or y_t. ZERO task IDs.
Runs on system Python 3.12 (rclpy + numpy 1.26.4).
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "still_perception"))
from still_perception.core import (  # noqa: E402
    DelayedOutcomeBuffer,
    FeatureConfig,
    extract_features,
    sector_min_ranges,
)


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class EpisodeCollector(Node):
    def __init__(self, env_cfg: dict, seed: int, max_sec_per_goal: float, sample_rate_hz: float = 10.0, apply_gaussian_noise: bool = False) -> None:
        super().__init__(
            "still_episode_collector",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.env_cfg = env_cfg
        self.cfg = FeatureConfig(sample_rate_hz=float(sample_rate_hz))
        self.rng = np.random.default_rng(seed)
        self.max_sec_per_goal = float(max_sec_per_goal)

        ln = env_cfg.get("lidar_noise", {})
        # Gazebo gpu_lidar now applies Gaussian noise directly; default False avoids double-counting
        self.noise_stddev = float(ln.get("gaussian_stddev", 0.0)) if apply_gaussian_noise else 0.0
        self.dropout_prob = float(ln.get("sector_dropout_prob", 0.0))
        self.max_dropout_w = int(ln.get("max_dropout_width", 0))

        self._scan: LaserScan | None = None
        self._odom: Odometry | None = None
        self._contact_latched = False
        self._prev_prox: np.ndarray | None = None
        self._delay_buf = DelayedOutcomeBuffer(self.cfg)
        self._goal = tuple(env_cfg["goals"][0])

        self.xs: list[np.ndarray] = []
        self.ys: list[np.ndarray] = []
        self.ep_starts: list[int] = []
        self.odom_xy: list[tuple[float, float]] = []
        self.contacts: list[int] = []
        self.min_clearances: list[float] = []
        self.goal_results: list[dict] = []

        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(Contacts, "/bumper/contacts", self._on_contact, 10)
        self._tf_buf = Buffer()
        self._tf_listener = TransformListener(self._tf_buf, self)
        self.nav_cli = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def _on_scan(self, msg: LaserScan) -> None:
        self._scan = msg

    def _on_odom(self, msg: Odometry) -> None:
        self._odom = msg

    def _on_contact(self, msg: Contacts) -> None:
        if len(msg.contacts) > 0:
            self._contact_latched = True

    def _sample_once(self) -> None:
        if self._scan is None or self._odom is None:
            return
        raw_ranges = np.asarray(self._scan.ranges, dtype=np.float32)
        sec = sector_min_ranges(
            raw_ranges,
            num_sectors=self.cfg.num_lidar_sectors,
            r_min=self.cfg.lidar_min_range,
            r_max=self.cfg.lidar_max_range,
            noise_stddev=self.noise_stddev,
            sector_dropout_prob=self.dropout_prob,
            max_dropout_width=self.max_dropout_w,
            rng=self.rng,
        )
        try:
            tf = self._tf_buf.lookup_transform("map", "base_footprint", rclpy.time.Time())
            px = float(tf.transform.translation.x)
            py = float(tf.transform.translation.y)
            yaw = _yaw_from_quat(tf.transform.rotation)
        except TransformException:
            p = self._odom.pose.pose.position
            px, py = float(p.x), float(p.y)
            yaw = _yaw_from_quat(self._odom.pose.pose.orientation)
        dx, dy = self._goal[0] - px, self._goal[1] - py
        bearing = math.atan2(dy, dx) - yaw
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        lin_v = float(self._odom.twist.twist.linear.x)
        ang_w = float(self._odom.twist.twist.angular.z)

        x_t, prox = extract_features(sec, self._prev_prox, lin_v, ang_w, bearing, self.cfg)
        self._prev_prox = prox
        contact_now = self._contact_latched
        self._contact_latched = False

        res = self._delay_buf.push(x_t, sec, contact=contact_now)
        if res is not None:
            _, x_past, y_past = res
            self.xs.append(x_past)
            self.ys.append(y_past)
            self.odom_xy.append((px, py))
            self.contacts.append(1 if contact_now else 0)
            self.min_clearances.append(float(sec.min()))

    def run_goals(self, goals: list[list[float]], cycles: int = 1) -> None:
        self.get_logger().info("Waiting for /scan, /odom, and NavigateToPose server...")
        while rclpy.ok() and (self._scan is None or self._odom is None):
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self.nav_cli.wait_for_server(timeout_sec=15.0):
            raise RuntimeError("NavigateToPose action server unavailable.")

        sample_period = 1.0 / self.cfg.sample_rate_hz
        ep_idx = 0
        for cyc in range(cycles):
            for gx, gy in goals:
                self._goal = (float(gx), float(gy))
                self._delay_buf.reset()
                self._prev_prox = None
                self.ep_starts.append(len(self.xs))

                pose = PoseStamped()
                pose.header.frame_id = "map"
                pose.header.stamp = self.get_clock().now().to_msg()
                pose.pose.position.x = float(gx)
                pose.pose.position.y = float(gy)
                pose.pose.orientation.w = 1.0

                goal_msg = NavigateToPose.Goal()
                goal_msg.pose = pose
                send_fut = self.nav_cli.send_goal_async(goal_msg)
                t_wall_start = time.monotonic()
                while rclpy.ok() and not send_fut.done():
                    rclpy.spin_once(self, timeout_sec=0.05)
                gh = send_fut.result()
                if gh is None or not gh.accepted:
                    self.get_logger().warn(f"Goal ({gx}, {gy}) rejected!")
                    self.goal_results.append({"goal": [gx, gy], "status": "rejected", "samples": 0})
                    continue

                res_fut = gh.get_result_async()
                n_before = len(self.xs)
                t_next = time.monotonic()
                collisions_ep = 0
                status_str = "timeout"

                while rclpy.ok():
                    rclpy.spin_once(self, timeout_sec=0.02)
                    now = time.monotonic()
                    if now >= t_next:
                        c_before = len(self.contacts)
                        self._sample_once()
                        if len(self.contacts) > c_before and self.contacts[-1]:
                            collisions_ep += 1
                        t_next = now + sample_period
                    if res_fut.done():
                        st = res_fut.result().status
                        status_str = "succeeded" if st == GoalStatus.STATUS_SUCCEEDED else f"status_{st}"
                        break
                    if (now - t_wall_start) >= self.max_sec_per_goal:
                        gh.cancel_goal_async()
                        break

                added = len(self.xs) - n_before
                self.goal_results.append({
                    "episode": ep_idx,
                    "cycle": cyc,
                    "goal": [gx, gy],
                    "status": status_str,
                    "samples": added,
                    "collisions": collisions_ep,
                    "elapsed_sec": round(time.monotonic() - t_wall_start, 2),
                })
                self.get_logger().info(
                    f"[Ep {ep_idx}] goal=({gx:.1f},{gy:.1f}) -> {status_str} | "
                    f"samples={added} | contacts={collisions_ep} | total={len(self.xs)}"
                )
                ep_idx += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True, help="A, B, C, or U")
    parser.add_argument("--cycles", type=int, default=2, help="How many loops over the env goal list")
    parser.add_argument("--max-sec", type=float, default=30.0, help="Max wall sec per goal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-rate-hz", type=float, default=10.0)
    parser.add_argument("--apply-gaussian-noise", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    env_key = args.env.upper()
    env_yaml = REPO_ROOT / "configs" / "env" / f"{env_key}.yaml"
    env_cfg = yaml.safe_load(env_yaml.read_text())

    out_path = pathlib.Path(args.out) if args.out else (REPO_ROOT / "results" / "episodes_v2" / f"env_{env_key}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = EpisodeCollector(
        env_cfg,
        seed=args.seed,
        max_sec_per_goal=args.max_sec,
        sample_rate_hz=args.sample_rate_hz,
        apply_gaussian_noise=args.apply_gaussian_noise,
    )
    try:
        node.run_goals(env_cfg["goals"], cycles=args.cycles)
    except KeyboardInterrupt:
        pass
    finally:
        if node.xs:
            x_arr = np.stack(node.xs, axis=0).astype(np.float32)
            y_arr = np.stack(node.ys, axis=0).astype(np.float32)
            np.savez_compressed(
                out_path,
                x=x_arr,
                y=y_arr,
                ep_starts=np.asarray(node.ep_starts, dtype=np.int64),
                odom_xy=np.asarray(node.odom_xy, dtype=np.float32),
                contacts=np.asarray(node.contacts, dtype=np.int8),
                min_clearances=np.asarray(node.min_clearances, dtype=np.float32),
            )
            pos_rate = float(y_arr.mean())
            kb = out_path.stat().st_size / 1024.0
            print(
                f"SAVED {out_path} | x={x_arr.shape} y={y_arr.shape} | "
                f"pos_rate={pos_rate:.3f} | size={kb:.1f} KiB | goals={len(node.goal_results)}"
            )
        else:
            print("WARNING: No samples collected!", file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
