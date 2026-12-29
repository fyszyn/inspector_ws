"""Colorize mono16 thermal imagery (Kelvin) with COLORMAP_INFERNO."""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from inspector_sensors.image_utils import decode_image, encode_rgb8


class ThermalColorizer(Node):
    """Convert raw L16 thermal frames to Inferno-colored rgb8 images."""

    def __init__(self):
        """Initialize parameters, subscriber, and publisher."""
        super().__init__('thermal_colorizer')
        self.declare_parameter('input_topic', '/inspector/thermal/image_raw')
        self.declare_parameter('output_topic', '/inspector/thermal/image_color')
        self.declare_parameter('resolution', 0.01)
        self.declare_parameter('min_temp_k', 240.0)
        self.declare_parameter('max_temp_k', 420.0)

        in_topic = str(self.get_parameter('input_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)
        self.publisher = self.create_publisher(
            Image, out_topic, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, in_topic, self.image_callback, qos_profile_sensor_data
        )

    def image_callback(self, message: Image) -> None:
        """Convert mono16 Kelvin frame into an INFERNO rgb8 Image."""
        try:
            raw = decode_image(message)
        except (KeyError, ValueError) as exc:
            self.get_logger().warning(f'Thermal decode error: {exc}')
            return

        resolution = float(self.get_parameter('resolution').value)
        min_k = float(self.get_parameter('min_temp_k').value)
        max_k = float(self.get_parameter('max_temp_k').value)

        if np.issubdtype(raw.dtype, np.integer):
            kelvin = raw.astype(np.float32) * resolution
        else:
            kelvin = raw.astype(np.float32)

        span = max(1e-3, max_k - min_k)
        norm = np.clip((kelvin - min_k) / span, 0.0, 1.0)
        gray_u8 = (norm * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(gray_u8, cv2.COLORMAP_INFERNO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.publisher.publish(encode_rgb8(rgb, message.header))


def main(args=None):
    """Run the thermal colorizer node."""
    rclpy.init(args=args)
    node = ThermalColorizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
