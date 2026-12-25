"""ROS 2 node publishing shared normalized features & delayed self-supervised targets."""

from __future__ import annotations

import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from still_perception.core import (
    DelayedOutcomeBuffer,
    FeatureConfig,
    extract_features,
    sector_min_ranges,
)


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class FeatureNode(Node):
    """Publishes:
      /still/features        (Float32MultiArray, length 76)
      /still/delayed_pair    (Float32MultiArray, [x_past (76) | y_past (36)])
    Strictly NO task IDs or oracle obstacle poses are ever emitted.
    """

    def __init__(self) -> None:
        super().__init__("still_feature_node")
        self.declare_parameter("env_config", "")
        self.declare_parameter("goal_x", 0.0)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("sample_rate_hz", 10.0)
        self.declare_parameter("apply_gaussian_noise", False)
        self.declare_parameter("seed", 0)

        self.cfg = FeatureConfig(sample_rate_hz=float(self.get_parameter("sample_rate_hz").value))
        self.goal_x = float(self.get_parameter("goal_x").value)
        self.goal_y = float(self.get_parameter("goal_y").value)
        apply_gauss = bool(self.get_parameter("apply_gaussian_noise").value)
        seed = int(self.get_parameter("seed").value)
        self.rng = np.random.default_rng(seed)

        self.noise_stddev = 0.0
        self.dropout_prob = 0.0
        self.max_dropout_w = 0
        env_path = self.get_parameter("env_config").get_parameter_value().string_value
        if env_path:
            with open(env_path, "r", encoding="utf-8") as fh:
                ecfg = yaml.safe_load(fh)
            ln = ecfg.get("lidar_noise", {})
            self.noise_stddev = float(ln.get("gaussian_stddev", 0.0)) if apply_gauss else 0.0
            self.dropout_prob = float(ln.get("sector_dropout_prob", 0.0))
            self.max_dropout_w = int(ln.get("max_dropout_width", 0))

        self._latest_scan: LaserScan | None = None
        self._latest_odom: Odometry | None = None
        self._contact_latched = False
        self._prev_prox: np.ndarray | None = None
        self._delay_buf = DelayedOutcomeBuffer(self.cfg)

        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(Contacts, "/bumper/contacts", self._on_contact, 10)
        self._tf_buf = Buffer()
        self._tf_listener = TransformListener(self._tf_buf, self)

        self.pub_feat = self.create_publisher(Float32MultiArray, "/still/features", 10)
        self.pub_pair = self.create_publisher(Float32MultiArray, "/still/delayed_pair", 10)
        self.create_timer(1.0 / self.cfg.sample_rate_hz, self._on_tick)

    def _on_scan(self, msg: LaserScan) -> None:
        self._latest_scan = msg

    def _on_odom(self, msg: Odometry) -> None:
        self._latest_odom = msg

    def _on_contact(self, msg: Contacts) -> None:
        if len(msg.contacts) > 0:
            self._contact_latched = True

    def _on_tick(self) -> None:
        if self._latest_scan is None or self._latest_odom is None:
            return

        ranges = sector_min_ranges(
            np.asarray(self._latest_scan.ranges, dtype=np.float32),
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
            p = self._latest_odom.pose.pose.position
            px, py = float(p.x), float(p.y)
            yaw = _yaw_from_quat(self._latest_odom.pose.pose.orientation)
        dx, dy = self.goal_x - px, self.goal_y - py
        goal_bearing = math.atan2(dy, dx) - yaw
        goal_bearing = math.atan2(math.sin(goal_bearing), math.cos(goal_bearing))

        lin_v = float(self._latest_odom.twist.twist.linear.x)
        ang_w = float(self._latest_odom.twist.twist.angular.z)

        x_t, prox = extract_features(ranges, self._prev_prox, lin_v, ang_w, goal_bearing, self.cfg)
        self._prev_prox = prox

        contact_now = self._contact_latched
        self._contact_latched = False

        feat_msg = Float32MultiArray()
        feat_msg.data = x_t.tolist()
        self.pub_feat.publish(feat_msg)

        ready = self._delay_buf.push(x_t, ranges, contact=contact_now)
        if ready is not None:
            _, x_past, y_past = ready
            pair_msg = Float32MultiArray()
            pair_msg.data = np.concatenate([x_past, y_past]).tolist()
            self.pub_pair.publish(pair_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = FeatureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
