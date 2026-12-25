"""ROS 2 bridge node forwarding shared features over local IPC to the .venv ML worker.

If the external ML worker is not connected yet (e.g., baseline B1), it safely
publishes a zero-risk grid and 100% speed limit so Nav2 runs unmodified.
"""

from __future__ import annotations

import json
import socket
import struct
import time

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.msg import SpeedLimit
from std_msgs.msg import Float32MultiArray

from still_predictor_bridge.risk_grid import compute_speed_limit_pct, risk_probs_to_grid


class RiskBridgeNode(Node):
    """Connects ROS 2 system Python <-> isolated .venv PyTorch/SNN worker via Unix socket.

    Using stdlib Unix domain socket avoids needing pyzmq inside system Python!
    Protocol: 4-byte big-endian uint32 length + UTF-8 JSON payload.
    """

    def __init__(self) -> None:
        super().__init__("still_risk_bridge")
        self.declare_parameter("socket_path", "/tmp/still_worker.sock")
        self.declare_parameter("num_sectors", 12)
        self.declare_parameter("num_horizons", 3)
        self.declare_parameter("grid_size_m", 4.0)
        self.declare_parameter("grid_resolution", 0.10)
        self.declare_parameter("enable_speed_limit", True)

        self.socket_path = self.get_parameter("socket_path").get_parameter_value().string_value
        self.num_sectors = int(self.get_parameter("num_sectors").value)
        self.num_horizons = int(self.get_parameter("num_horizons").value)
        self.grid_size_m = float(self.get_parameter("grid_size_m").value)
        self.resolution = float(self.get_parameter("grid_resolution").value)
        self.enable_speed_limit = bool(self.get_parameter("enable_speed_limit").value)

        self._sock: socket.socket | None = None
        self._last_conn_attempt = 0.0
        self.create_subscription(Float32MultiArray, "/still/features", self._on_features, 10)
        self.create_subscription(Float32MultiArray, "/still/delayed_pair", self._on_pair, 10)

        self.pub_grid = self.create_publisher(OccupancyGrid, "/still/risk_costmap", 5)
        self.pub_speed = self.create_publisher(SpeedLimit, "/speed_limit", 5)

    def _ensure_conn(self) -> bool:
        if self._sock is not None:
            return True
        now = time.monotonic()
        if (now - self._last_conn_attempt) < 1.0:
            return False
        self._last_conn_attempt = now
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.05)
            s.connect(self.socket_path)
            self._sock = s
            self.get_logger().info(f"Connected to ML worker at {self.socket_path}")
            return True
        except OSError as exc:
            self.get_logger().warn(f"Connect failed to {self.socket_path}: {exc}")
            return False

    def _rpc(self, payload: dict) -> dict | None:
        if not self._ensure_conn():
            return None
        try:
            raw = json.dumps(payload).encode("utf-8")
            self._sock.sendall(struct.pack("!I", len(raw)) + raw)
            hdr = self._recv_exact(4)
            if hdr is None:
                raise ConnectionError("EOF from worker")
            (length,) = struct.unpack("!I", hdr)
            body = self._recv_exact(length)
            if body is None:
                raise ConnectionError("EOF reading worker body")
            return json.loads(body.decode("utf-8"))
        except (OSError, ValueError) as exc:
            self.get_logger().warn(f"Worker RPC failed ({exc}); resetting socket.")
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            return None

    def _recv_exact(self, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _on_features(self, msg: Float32MultiArray) -> None:
        resp = self._rpc({"type": "predict", "x": list(msg.data)})
        if resp is not None and "risk_probs" in resp:
            probs = np.asarray(resp["risk_probs"], dtype=np.float32)
        else:
            probs = np.zeros(self.num_sectors * self.num_horizons, dtype=np.float32)

        self._publish_grid(probs)
        if self.enable_speed_limit:
            pct = compute_speed_limit_pct(probs, self.num_sectors, self.num_horizons)
            sl = SpeedLimit()
            sl.header.stamp = self.get_clock().now().to_msg()
            sl.header.frame_id = "base_footprint"
            sl.percentage = True
            sl.speed_limit = float(pct)
            self.pub_speed.publish(sl)

    def _on_pair(self, msg: Float32MultiArray) -> None:
        # Fire-and-forget delayed self-supervised adaptation step (no task ID)
        self._rpc({"type": "adapt", "pair": list(msg.data)})

    def _publish_grid(self, probs: np.ndarray) -> None:
        grid = risk_probs_to_grid(
            probs,
            num_sectors=self.num_sectors,
            num_horizons=self.num_horizons,
            grid_size_m=self.grid_size_m,
            resolution=self.resolution,
        )
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.info.resolution = self.resolution
        msg.info.width = grid.shape[1]
        msg.info.height = grid.shape[0]
        msg.info.origin.position.x = -self.grid_size_m / 2.0
        msg.info.origin.position.y = -self.grid_size_m / 2.0
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.reshape(-1).tolist()
        self.pub_grid.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = RiskBridgeNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
