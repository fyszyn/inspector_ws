"""Convert single-beam LaserScan from gpu_lidar to sensor_msgs/Range."""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Range


class RangeNode(Node):
    """Bridge /inspector/range_scan (LaserScan) to /inspector/range (Range)."""

    def __init__(self):
        """Initialize subscription and Range publisher."""
        super().__init__('range_node')
        self.declare_parameter('input_topic', '/inspector/range_scan')
        self.declare_parameter('output_topic', '/inspector/range')
        self.declare_parameter('field_of_view', 0.02)

        in_topic = str(self.get_parameter('input_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)
        self.publisher = self.create_publisher(
            Range, out_topic, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, in_topic, self.scan_callback, qos_profile_sensor_data
        )

    def scan_callback(self, message: LaserScan) -> None:
        """Republish first finite range beam as sensor_msgs/Range."""
        out = Range()
        out.header = message.header
        out.radiation_type = Range.INFRARED
        out.field_of_view = float(self.get_parameter('field_of_view').value)
        out.min_range = float(message.range_min)
        out.max_range = float(message.range_max)
        if message.ranges:
            val = float(message.ranges[0])
            out.range = val if math.isfinite(val) else float('inf')
        else:
            out.range = float('inf')
        self.publisher.publish(out)


def main(args=None):
    """Run the range converter node."""
    rclpy.init(args=args)
    node = RangeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
