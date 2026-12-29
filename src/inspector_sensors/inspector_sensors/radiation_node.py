"""Publish simulated inverse-square radiation telemetry at 5 Hz."""

import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from inspector_interfaces.msg import Radiation
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
import yaml


def _load_source_xyz(default_xyz):
    """Load radiation_source xyz from damage_manifest.yaml when available."""
    try:
        share = Path(get_package_share_directory('inspector_gazebo'))
        manifest_path = share / 'worlds' / 'damage_manifest.yaml'
        if manifest_path.is_file():
            data = yaml.safe_load(manifest_path.read_text(encoding='utf-8')) or {}
            src = data.get('radiation_source', {})
            xyz = src.get('xyz')
            if isinstance(xyz, list) and len(xyz) == 3:
                return [float(v) for v in xyz]
    except Exception:
        pass
    return list(default_xyz)


class RadiationNode(Node):
    """Compute inverse-square radiation dose from source poses plus Gaussian noise."""

    ALERT_OK = 0
    ALERT_WARN = 1
    ALERT_CRIT = 2

    def __init__(self):
        """Initialize parameters, subscriptions, and 5 Hz publisher."""
        super().__init__('radiation_node')
        default_xyz = _load_source_xyz([0.3, -2.9, 0.85])
        self.declare_parameter('source_xyz', default_xyz)
        self.declare_parameter('source_strength', 45.0)
        self.declare_parameter('background_usv_hr', 0.15)
        self.declare_parameter('noise_std', 0.08)
        self.declare_parameter('min_distance_m', 0.25)
        self.declare_parameter('warn_threshold', 8.0)
        self.declare_parameter('crit_threshold', 25.0)
        self.declare_parameter('rate_hz', 5.0)
        self.declare_parameter('seed', 42)

        seed = int(self.get_parameter('seed').value)
        self.rng = np.random.default_rng(seed)
        self.robot_xyz = [4.0, 0.0, 0.0]

        self.publisher = self.create_publisher(
            Radiation, '/inspector/radiation', 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, '/inspector/radiation_markers', 10
        )
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )
        rate_hz = max(0.5, float(self.get_parameter('rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self.publish_reading)

    def odom_callback(self, message: Odometry) -> None:
        """Store latest robot position in world/odom frame."""
        pos = message.pose.pose.position
        self.robot_xyz = [float(pos.x), float(pos.y), float(pos.z)]

    def publish_reading(self) -> None:
        """Publish inverse-square radiation reading and RViz hazard markers."""
        src = [float(v) for v in self.get_parameter('source_xyz').value]
        strength = float(self.get_parameter('source_strength').value)
        bg = float(self.get_parameter('background_usv_hr').value)
        noise_std = float(self.get_parameter('noise_std').value)
        min_d = float(self.get_parameter('min_distance_m').value)
        warn_t = float(self.get_parameter('warn_threshold').value)
        crit_t = float(self.get_parameter('crit_threshold').value)

        dx = self.robot_xyz[0] - src[0]
        dy = self.robot_xyz[1] - src[1]
        dz = self.robot_xyz[2] - src[2]
        dist = max(min_d, math.sqrt(dx * dx + dy * dy + dz * dz))

        noise = float(self.rng.normal(0.0, noise_std)) if noise_std > 0.0 else 0.0
        dose = max(0.0, bg + strength / (dist * dist) + noise)

        if dose >= crit_t:
            level = self.ALERT_CRIT
        elif dose >= warn_t:
            level = self.ALERT_WARN
        else:
            level = self.ALERT_OK

        now_msg = self.get_clock().now().to_msg()
        msg = Radiation()
        msg.header.stamp = now_msg
        msg.header.frame_id = 'base_link'
        msg.usv_per_hr = float(dose)
        msg.alert_level = level
        self.publisher.publish(msg)
        self._publish_markers(src, strength, warn_t, crit_t, now_msg)

    def _publish_markers(self, src, strength, warn_t, crit_t, stamp) -> None:
        """Publish radiation source and warn/crit shell spheres for RViz2."""
        markers = MarkerArray()
        r_crit = math.sqrt(max(0.04, strength / max(0.1, crit_t)))
        r_warn = math.sqrt(max(0.09, strength / max(0.1, warn_t)))
        specs = [
            (0, 0.24, (0.12, 0.90, 0.24, 0.95)),
            (1, 2.0 * r_crit, (1.0, 0.18, 0.12, 0.22)),
            (2, 2.0 * r_warn, (1.0, 0.72, 0.10, 0.12)),
        ]
        for mid, diam, rgba in specs:
            marker = Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = 'world'
            marker.ns = 'radiation_zone'
            marker.id = mid
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = src[0]
            marker.pose.position.y = src[1]
            marker.pose.position.z = src[2]
            marker.pose.orientation.w = 1.0
            marker.scale.x = diam
            marker.scale.y = diam
            marker.scale.z = diam
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = rgba
            markers.markers.append(marker)
        self.marker_pub.publish(markers)


def main(args=None):
    """Run the radiation publisher."""
    rclpy.init(args=args)
    node = RadiationNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
