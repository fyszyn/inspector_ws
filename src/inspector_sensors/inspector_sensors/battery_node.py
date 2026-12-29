"""Publish a simple simulated battery state."""

import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import BatteryState


class BatteryNode(Node):
    """Publish battery charge and voltage telemetry."""

    def __init__(self):
        super().__init__('battery_node')
        self.declare_parameter('capacity_ah', 20.0)
        self.declare_parameter('discharge_current_a', 0.4)
        self.started_at = time.monotonic()
        self.publisher = self.create_publisher(
            BatteryState, '/inspector/battery', 10
        )
        self.timer = self.create_timer(1.0, self.publish_state)

    def publish_state(self):
        """Publish charge remaining under a fixed simulated load."""
        capacity_ah = max(0.1, float(self.get_parameter('capacity_ah').value))
        discharge_current = max(
            0.0, float(self.get_parameter('discharge_current_a').value)
        )
        elapsed = time.monotonic() - self.started_at
        remaining = max(
            0.0, 1.0 - elapsed * discharge_current / (capacity_ah * 3600.0)
        )
        message = BatteryState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = 'base_link'
        message.voltage = 28.0
        message.current = -discharge_current
        message.charge = capacity_ah * remaining
        message.capacity = capacity_ah
        message.percentage = remaining
        message.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
        message.present = True
        self.publisher.publish(message)


def main(args=None):
    """Run the battery telemetry publisher."""
    rclpy.init(args=args)
    node = BatteryNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
