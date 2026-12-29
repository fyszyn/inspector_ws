"""Rotate body-frame thruster wrench by R(q) and publish Gazebo EntityWrench."""

from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Entity, EntityWrench
from sensor_msgs.msg import Imu

from inspector_control.quaternion_utils import rotate_vector_by_quaternion


class WrenchBridgeNode(Node):
    """Transform body-frame thruster commands into world-frame EntityWrench."""

    def __init__(self):
        """Initialize subscriptions, publisher, and physics-step timer."""
        super().__init__('wrench_bridge_node')
        self.declare_parameter('entity_name', 'inspector::base_link')
        self.declare_parameter('wrench_topic', '/world/space_world/wrench')
        self.declare_parameter('thruster_topic', '/inspector/thruster_cmd')
        self.declare_parameter('publish_rate_hz', 500.0)
        self.declare_parameter('use_world_rotation', True)

        self.latest_wrench = Wrench()
        self.quat_odom = None
        self.quat_imu = None

        out_topic = str(self.get_parameter('wrench_topic').value)
        in_topic = str(self.get_parameter('thruster_topic').value)

        self.entity_pub = self.create_publisher(EntityWrench, out_topic, 10)
        self.create_subscription(Wrench, in_topic, self.wrench_callback, 10)
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )
        self.create_subscription(
            Imu, '/inspector/imu', self.imu_callback, qos_profile_sensor_data
        )

        rate_hz = max(10.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self.publish_entity_wrench)

    def wrench_callback(self, message: Wrench) -> None:
        """Store latest clamped body-frame wrench command."""
        self.latest_wrench = message

    def odom_callback(self, message: Odometry) -> None:
        """Store latest world-frame robot orientation from odometry."""
        ori = message.pose.pose.orientation
        self.quat_odom = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))

    def imu_callback(self, message: Imu) -> None:
        """Store latest orientation from IMU as fallback."""
        ori = message.orientation
        self.quat_imu = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))

    def _current_quaternion(self):
        """Return world->body orientation quaternion, preferring odom."""
        if self.quat_odom is not None:
            return self.quat_odom
        if self.quat_imu is not None:
            return self.quat_imu
        return (0.0, 0.0, 0.0, 1.0)

    def publish_entity_wrench(self) -> None:
        """Rotate body force and torque by R(q) and publish EntityWrench."""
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
        # Skip zero-wrench messages to avoid unnecessary Gazebo transport traffic
        if (
            abs(f_body[0]) < 1e-6 and abs(f_body[1]) < 1e-6 and abs(f_body[2]) < 1e-6
            and abs(t_body[0]) < 1e-6 and abs(t_body[1]) < 1e-6 and abs(t_body[2]) < 1e-6
        ):
            return

        if bool(self.get_parameter('use_world_rotation').value):
            q = self._current_quaternion()
            f_world = rotate_vector_by_quaternion(f_body, q)
            t_world = rotate_vector_by_quaternion(t_body, q)
        else:
            f_world = f_body
            t_world = t_body

        msg = EntityWrench()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.entity.name = str(self.get_parameter('entity_name').value)
        msg.entity.type = Entity.LINK
        msg.wrench.force.x = f_world[0]
        msg.wrench.force.y = f_world[1]
        msg.wrench.force.z = f_world[2]
        msg.wrench.torque.x = t_world[0]
        msg.wrench.torque.y = t_world[1]
        msg.wrench.torque.z = t_world[2]
        self.entity_pub.publish(msg)


def main(args=None):
    """Run the world-frame EntityWrench bridge node."""
    rclpy.init(args=args)
    node = WrenchBridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
