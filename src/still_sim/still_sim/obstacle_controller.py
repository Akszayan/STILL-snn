"""Deterministic Python controller for scripted dynamic obstacles in Gazebo Sim 8.

Supports ping_pong, loop, and stop_and_go trajectories computed strictly as a
function of simulation time so lockstep and multi-seed runs are reproducible.
"""

from __future__ import annotations

import math
from typing import Any

try:
    import rclpy
    from rclpy.node import Node
except ImportError:  # Allow importing pure trajectory helper without ROS 2
    rclpy = None
    Node = object
import yaml

try:
    import gz.transport13 as gzt
    from gz.msgs10.boolean_pb2 import Boolean as GzBoolean
    from gz.msgs10.pose_v_pb2 import Pose_V as GzPoseV
except ImportError:
    gzt = None
    GzBoolean = None
    GzPoseV = None


def evaluate_obstacle_xy(obs: dict[str, Any], sim_time: float, dt: float = 0.05) -> tuple[float, float]:
    """Pure deterministic function mapping (obstacle_spec, sim_time) -> (x, y)."""
    wps = [tuple(map(float, p)) for p in obs["waypoints"]]
    if len(wps) == 1 or obs.get("speed", 0.0) <= 0.0:
        return wps[0]

    speed = float(obs["speed"])
    pattern = obs.get("pattern", "ping_pong")

    if pattern == "ping_pong":
        path = wps + list(reversed(wps[1:-1])) if len(wps) > 2 else wps
        # Close back to start
        segs = [(path[i], path[(i + 1) % len(path)]) for i in range(len(path))]
    elif pattern == "loop":
        segs = [(wps[i], wps[(i + 1) % len(wps)]) for i in range(len(wps))]
    elif pattern == "stop_and_go":
        segs = [(wps[0], wps[1]), (wps[1], wps[0])]
    else:
        raise ValueError(f"Unknown dynamic obstacle pattern: {pattern}")

    lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]
    durations = [L / speed for L in lengths]
    pause_sec = float(obs.get("pause_steps", 0)) * dt if pattern == "stop_and_go" else 0.0
    total_period = sum(d + pause_sec for d in durations)
    if total_period <= 1e-9:
        return wps[0]

    t = sim_time % total_period
    for (a, b), d in zip(segs, durations):
        if t <= d:
            u = t / d if d > 1e-9 else 0.0
            return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
        t -= d
        if pause_sec > 0.0:
            if t <= pause_sec:
                return b
            t -= pause_sec
    return wps[0]


class ObstacleControllerNode(Node):
    """Moves dynamic obstacles inside Gazebo Sim 8 atomically via gz.transport13 set_pose_vector."""

    def __init__(self) -> None:
        super().__init__("still_obstacle_controller")
        self.declare_parameter("env_config", "")
        self.declare_parameter("update_hz", 20.0)
        cfg_path = self.get_parameter("env_config").get_parameter_value().string_value
        update_hz = float(self.get_parameter("update_hz").value)

        if not cfg_path:
            raise ValueError("Parameter 'env_config' must point to a configs/env/*.yaml file.")

        with open(cfg_path, "r", encoding="utf-8") as fh:
            self.cfg = yaml.safe_load(fh)

        self.world_name = self.cfg["world_name"]
        self.obstacles = self.cfg.get("dynamic_obstacles", [])
        self.dt = 1.0 / max(update_hz, 1.0)
        self._gz_node = None
        self._srv_name = f"/world/{self.world_name}/set_pose_vector"

        if not self.obstacles:
            self.get_logger().info(f"World {self.world_name} has no dynamic obstacles; node idling.")
            return

        if gzt is None:
            raise RuntimeError("gz.transport13 Python bindings not available.")

        self._gz_node = gzt.Node()
        self.get_logger().info(
            f"Driving {len(self.obstacles)} dynamic obstacles on {self._srv_name} at {update_hz:.1f} Hz (gz.transport13)"
        )
        self.timer = self.create_timer(self.dt, self._on_tick)

    def _on_tick(self) -> None:
        if self._gz_node is None:
            return
        sim_time = self.get_clock().now().nanoseconds * 1e-9
        msg = GzPoseV()
        for obs in self.obstacles:
            x, y = evaluate_obstacle_xy(obs, sim_time, dt=self.dt)
            p = msg.pose.add()
            p.name = obs["name"]
            p.position.x = float(x)
            p.position.y = float(y)
            p.position.z = float(obs.get("length", 0.9)) / 2.0
            p.orientation.w = 1.0
        # Non-blocking short timeout so timer never stalls ROS callbacks
        self._gz_node.request(self._srv_name, msg, GzPoseV, GzBoolean, 20)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = ObstacleControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
