"""Publish the dynamic odom-to-base transform from simulated odometry."""

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class OdomTfBroadcaster(Node):
    """Convert the odometry pose into the dynamic TF tree edge."""

    def __init__(self):
        super().__init__('odom_tf_broadcaster')
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(
            Odometry, '/inspector/odom', self.odom_callback, 10
        )

    def odom_callback(self, message):
        """Broadcast the odometry pose as odom-to-base_link."""
        pose = message.pose.pose
        transform = TransformStamped()
        transform.header = message.header
        transform.header.frame_id = message.header.frame_id or 'odom'
        transform.child_frame_id = message.child_frame_id or 'base_link'
        transform.transform.translation.x = pose.position.x
        transform.transform.translation.y = pose.position.y
        transform.transform.translation.z = pose.position.z
        transform.transform.rotation = pose.orientation
        self.broadcaster.sendTransform(transform)


def main(args=None):
    """Run the dynamic transform broadcaster."""
    rclpy.init(args=args)
    node = OdomTfBroadcaster()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
