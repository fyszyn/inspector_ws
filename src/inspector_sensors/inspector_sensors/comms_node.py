"""Publish simulated communications-link telemetry with LoS occlusion at 2 Hz."""

import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from inspector_interfaces.msg import CommsLink
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
import yaml


def _load_relay_xyz(default_xyz):
    """Load comms_relay xyz from damage_manifest.yaml when available."""
    try:
        share = Path(get_package_share_directory('inspector_gazebo'))
        manifest_path = share / 'worlds' / 'damage_manifest.yaml'
        if manifest_path.is_file():
            data = yaml.safe_load(manifest_path.read_text(encoding='utf-8')) or {}
            relay = data.get('comms_relay', {})
            xyz = relay.get('xyz')
            if isinstance(xyz, list) and len(xyz) == 3:
                return [float(v) for v in xyz]
    except Exception:
        pass
    return list(default_xyz)


def segment_intersects_aabb(p0, p1, box_min, box_max) -> bool:
    """Return True if line segment p0->p1 intersects the axis-aligned box."""
    t_min = 0.0
    t_max = 1.0
    for axis in range(3):
        d = p1[axis] - p0[axis]
        if abs(d) < 1e-9:
            if p0[axis] < box_min[axis] or p0[axis] > box_max[axis]:
                return False
        else:
            inv_d = 1.0 / d
            t1 = (box_min[axis] - p0[axis]) * inv_d
            t2 = (box_max[axis] - p0[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


class CommsNode(Node):
    """Simulate RF link quality with free-space loss and satellite occlusion."""

    # Satellite bus and solar wings AABBs matching satellite/model.sdf
    OCCLUDER_BOXES = (
        ((-0.80, -0.80, -0.80), (0.80, 0.80, 0.80)),
        ((-0.025, -3.40, -0.60), (0.02, -1.00, 0.60)),
        ((-0.025, 1.00, -0.60), (0.02, 3.40, 0.60)),
    )

    def __init__(self):
        """Initialize parameters, subscriptions, and 2 Hz publisher."""
        super().__init__('comms_node')
        default_xyz = _load_relay_xyz([-6.0, 3.0, 2.0])
        self.declare_parameter('relay_xyz', default_xyz)
        self.declare_parameter('tx_power_dbm', -35.0)
        self.declare_parameter('los_loss_db', 42.0)
        self.declare_parameter('min_rssi_dbm', -90.0)
        self.declare_parameter('noise_std_db', 0.8)
        self.declare_parameter('rate_hz', 2.0)
        self.declare_parameter('seed', 42)

        seed = int(self.get_parameter('seed').value)
        self.rng = np.random.default_rng(seed)
        self.robot_xyz = [4.0, 0.0, 0.0]

        self.publisher = self.create_publisher(
            CommsLink, '/inspector/comms', 10
        )
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )
        rate_hz = max(0.5, float(self.get_parameter('rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self.publish_status)

    def odom_callback(self, message: Odometry) -> None:
        """Store latest robot position in world/odom frame."""
        pos = message.pose.pose.position
        self.robot_xyz = [float(pos.x), float(pos.y), float(pos.z)]

    def is_los_blocked(self, robot_xyz, relay_xyz) -> bool:
        """Check whether any satellite structure AABB blocks line of sight."""
        return any(
            segment_intersects_aabb(robot_xyz, relay_xyz, bmin, bmax)
            for bmin, bmax in self.OCCLUDER_BOXES
        )

    def publish_status(self) -> None:
        """Publish RSSI, packet loss, link_ok, and los_blocked."""
        relay = [float(v) for v in self.get_parameter('relay_xyz').value]
        tx_power = float(self.get_parameter('tx_power_dbm').value)
        los_loss = float(self.get_parameter('los_loss_db').value)
        min_rssi = float(self.get_parameter('min_rssi_dbm').value)
        noise_std = float(self.get_parameter('noise_std_db').value)

        dx = self.robot_xyz[0] - relay[0]
        dy = self.robot_xyz[1] - relay[1]
        dz = self.robot_xyz[2] - relay[2]
        dist = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))

        los_blocked = self.is_los_blocked(self.robot_xyz, relay)
        noise = float(self.rng.normal(0.0, noise_std)) if noise_std > 0.0 else 0.0
        rssi = tx_power - 20.0 * math.log10(dist) - (los_loss if los_blocked else 0.0) + noise

        if los_blocked:
            packet_loss = min(100.0, max(65.0, 80.0 + (-rssi - 95.0) * 1.5))
        else:
            margin = rssi - min_rssi
            packet_loss = float(np.clip(100.0 / (1.0 + math.exp(0.35 * margin)), 0.1, 99.0))

        msg = CommsLink()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.rssi_dbm = float(rssi)
        msg.packet_loss_pct = float(packet_loss)
        msg.los_blocked = bool(los_blocked)
        msg.link_ok = bool((not los_blocked) and rssi >= min_rssi and packet_loss < 20.0)
        self.publisher.publish(msg)


def main(args=None):
    """Run the communications publisher."""
    rclpy.init(args=args)
    node = CommsNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
