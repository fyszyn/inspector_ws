"""Monitor sensor topic rates and publish DiagnosticArray health at 1 Hz."""

from collections import deque
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from inspector_interfaces.msg import CommsLink, Radiation
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Image, Imu, LaserScan, PointCloud2


class HealthMonitor(Node):
    """Rate watchdog publishing online/degraded/offline diagnostics at 1 Hz."""

    def __init__(self):
        """Initialize monitored topics, subscriptions, and 1 Hz diagnostic timer."""
        super().__init__('health_monitor')
        self.declare_parameter('degraded_timeout_s', 1.5)
        self.declare_parameter('offline_timeout_s', 4.0)
        self.declare_parameter('freeze_topic', '')
        self.declare_parameter('freeze_duration_s', 0.0)

        self.start_wall = time.monotonic()
        self.last_seen = {}
        self.stamps = {}

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.monitored = [
            (Image, '/inspector/rgb/image_raw', qos_profile_sensor_data, 15.0),
            (Image, '/inspector/thermal/image_raw', qos_profile_sensor_data, 10.0),
            (Image, '/inspector/thermal/image_color', qos_profile_sensor_data, 10.0),
            (Image, '/inspector/depth/image_raw', qos_profile_sensor_data, 10.0),
            (Image, '/inspector/depth/image_color', qos_profile_sensor_data, 10.0),
            (PointCloud2, '/inspector/depth/points', qos_profile_sensor_data, 10.0),
            (Imu, '/inspector/imu', qos_profile_sensor_data, 50.0),
            (BatteryState, '/inspector/battery', qos_profile_sensor_data, 2.0),
            (LaserScan, '/inspector/range_scan', qos_profile_sensor_data, 10.0),
            (Odometry, '/inspector/odom', reliable_qos, 30.0),
            (Radiation, '/inspector/radiation', reliable_qos, 5.0),
            (CommsLink, '/inspector/comms', reliable_qos, 2.0),
        ]

        self.publisher = self.create_publisher(
            DiagnosticArray, '/inspector/health', 10
        )
        self.subs = [
            self.create_subscription(
                msg_type,
                topic,
                lambda _msg, t=topic: self.record_heartbeat(t),
                qos,
            )
            for msg_type, topic, qos, _expected_hz in self.monitored
        ]
        self.timer = self.create_timer(1.0, self.publish_health)

    def _now_seconds(self) -> float:
        """Return simulation time in seconds, falling back to monotonic wall time."""
        ros_sec = self.get_clock().now().nanoseconds * 1e-9
        return ros_sec if ros_sec > 0.0 else (time.monotonic() - self.start_wall)

    def record_heartbeat(self, topic: str) -> None:
        """Record arrival timestamp unless test-mode freeze injection is active."""
        freeze_topic = str(self.get_parameter('freeze_topic').value)
        freeze_dur = float(self.get_parameter('freeze_duration_s').value)
        if freeze_topic == topic and freeze_dur > 0.0:
            if (time.monotonic() - self.start_wall) < freeze_dur:
                return

        now_s = self._now_seconds()
        self.last_seen[topic] = now_s
        hist = self.stamps.setdefault(topic, deque(maxlen=60))
        hist.append(now_s)

    def _compute_rate(self, topic: str, now_s: float) -> float:
        """Compute recent message rate in Hz over a 3-second sliding window."""
        hist = self.stamps.get(topic)
        if not hist or len(hist) < 2:
            return 0.0
        cutoff = now_s - 3.0
        recent = [t for t in hist if t >= cutoff]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        if span <= 1e-6:
            return 0.0
        return (len(recent) - 1) / span

    def publish_health(self) -> None:
        """Publish DiagnosticArray with per-sensor status and aggregate state."""
        now_s = self._now_seconds()
        degraded_t = float(self.get_parameter('degraded_timeout_s').value)
        offline_t = float(self.get_parameter('offline_timeout_s').value)

        diag_array = DiagnosticArray()
        diag_array.header.stamp = self.get_clock().now().to_msg()
        diag_array.header.frame_id = 'base_link'

        worst_level = DiagnosticStatus.OK
        worst_label = 'online'

        for _msg_type, topic, _qos, expected_hz in self.monitored:
            age = (
                float('inf')
                if topic not in self.last_seen
                else max(0.0, now_s - self.last_seen[topic])
            )
            rate_hz = self._compute_rate(topic, now_s)

            if age > offline_t:
                level = DiagnosticStatus.ERROR
                label = 'offline'
            elif age > degraded_t or (expected_hz >= 2.0 and rate_hz < 0.4 * expected_hz):
                level = DiagnosticStatus.WARN
                label = 'degraded'
            else:
                level = DiagnosticStatus.OK
                label = 'online'

            if level > worst_level:
                worst_level = level
                worst_label = label

            status = DiagnosticStatus()
            status.level = level
            status.name = topic
            status.message = label
            status.hardware_id = 'space_inspector'
            status.values = [
                KeyValue(key='state', value=label),
                KeyValue(key='rate_hz', value=f'{rate_hz:.2f}'),
                KeyValue(key='expected_hz', value=f'{expected_hz:.2f}'),
                KeyValue(
                    key='age_s',
                    value='inf' if age == float('inf') else f'{age:.2f}',
                ),
            ]
            diag_array.status.append(status)

        summary = DiagnosticStatus()
        summary.level = worst_level
        summary.name = 'system_health'
        summary.message = worst_label
        summary.hardware_id = 'space_inspector'
        summary.values = [KeyValue(key='state', value=worst_label)]
        diag_array.status.insert(0, summary)

        self.publisher.publish(diag_array)


def main(args=None):
    """Run the health monitor."""
    rclpy.init(args=args)
    node = HealthMonitor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
