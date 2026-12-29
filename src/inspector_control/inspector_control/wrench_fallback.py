"""Fallback Ignition Transport wrench publisher when ros_gz lacks EntityWrench."""

import subprocess

from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from inspector_control.quaternion_utils import rotate_vector_by_quaternion

try:
    import ignition.msgs.entity_pb2 as ign_entity_pb2
    import ignition.msgs.entity_wrench_pb2 as ign_wrench_pb2
    from ignition.transport11 import Node as IgnNode
    HAS_IGN_TRANSPORT = True
except ImportError:
    HAS_IGN_TRANSPORT = False


class WrenchFallbackNode(Node):
    """Forward /inspector/thruster_cmd directly to Gazebo via ignition.transport11."""

    def __init__(self):
        """Initialize ROS subscriptions and Ignition Transport publisher."""
        super().__init__('wrench_fallback')
        self.declare_parameter('entity_name', 'inspector::base_link')
        self.declare_parameter('gz_topic', '/world/space_world/wrench')
        self.declare_parameter('thruster_topic', '/inspector/thruster_cmd')
        self.declare_parameter('publish_rate_hz', 500.0)

        self.latest_wrench = Wrench()
        self.quat_odom = None
        self.quat_imu = None

        self.gz_topic = str(self.get_parameter('gz_topic').value)
        self.entity_name = str(self.get_parameter('entity_name').value)

        self.ign_node = None
        self.ign_pub = None
        if HAS_IGN_TRANSPORT:
            self.ign_node = IgnNode()
            self.ign_pub = self.ign_node.advertise(
                self.gz_topic, ign_wrench_pb2.EntityWrench
            )
            self.get_logger().info(
                f'Using ignition.transport11 publisher on {self.gz_topic}'
            )
        else:
            self.get_logger().warning(
                'ignition.transport11 not available; falling back to ign topic CLI'
            )

        in_topic = str(self.get_parameter('thruster_topic').value)
        self.create_subscription(Wrench, in_topic, self.wrench_callback, 10)
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )
        self.create_subscription(
            Imu, '/inspector/imu', self.imu_callback, qos_profile_sensor_data
        )

        rate_hz = float(self.get_parameter('publish_rate_hz').value)
        if not HAS_IGN_TRANSPORT:
            rate_hz = min(rate_hz, 20.0)
        self.timer = self.create_timer(1.0 / max(1.0, rate_hz), self.forward_wrench)

    def wrench_callback(self, message: Wrench) -> None:
        """Store latest body-frame thruster command."""
        self.latest_wrench = message

    def odom_callback(self, message: Odometry) -> None:
        """Store latest world orientation from odometry."""
        ori = message.pose.pose.orientation
        self.quat_odom = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))

    def imu_callback(self, message: Imu) -> None:
        """Store latest orientation from IMU."""
        ori = message.orientation
        self.quat_imu = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))

    def _current_quaternion(self):
        if self.quat_odom is not None:
            return self.quat_odom
        if self.quat_imu is not None:
            return self.quat_imu
        return (0.0, 0.0, 0.0, 1.0)

    def forward_wrench(self) -> None:
        """Rotate body-frame wrench by R(q) and publish to Gazebo."""
        f_body = (
            float(self.latest_wrench.force.x),
            float(self.latest_wrench.force.y),
            float(self.latest_wrench.force.z),
        )
        t_body = (
            float(self.latest_wrench.torque.x),
            float(self.latest_wrench.torque.y),
            float(self.latest_wrench.torque.z),
        )
        if (
            abs(f_body[0]) < 1e-6 and abs(f_body[1]) < 1e-6 and abs(f_body[2]) < 1e-6
            and abs(t_body[0]) < 1e-6 and abs(t_body[1]) < 1e-6 and abs(t_body[2]) < 1e-6
        ):
            return

        q = self._current_quaternion()
        fx, fy, fz = rotate_vector_by_quaternion(f_body, q)
        tx, ty, tz = rotate_vector_by_quaternion(t_body, q)

        if self.ign_pub is not None:
            msg = ign_wrench_pb2.EntityWrench()
            msg.entity.name = self.entity_name
            msg.entity.type = ign_entity_pb2.Entity.LINK
            msg.wrench.force.x = fx
            msg.wrench.force.y = fy
            msg.wrench.force.z = fz
            msg.wrench.torque.x = tx
            msg.wrench.torque.y = ty
            msg.wrench.torque.z = tz
            self.ign_pub.publish(msg)
            return

        payload = (
            f'entity: {{name: "{self.entity_name}", type: LINK}}, '
            f'wrench: {{force: {{x: {fx:.4f}, y: {fy:.4f}, z: {fz:.4f}}}, '
            f'torque: {{x: {tx:.4f}, y: {ty:.4f}, z: {tz:.4f}}}}}'
        )
        try:
            subprocess.run(
                [
                    'ign', 'topic',
                    '-t', self.gz_topic,
                    '-m', 'ignition.msgs.EntityWrench',
                    '-p', payload,
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.2,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def main(args=None):
    """Run the Ignition Transport wrench fallback node."""
    rclpy.init(args=args)
    node = WrenchFallbackNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
