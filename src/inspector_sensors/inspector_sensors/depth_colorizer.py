"""Colorize 32FC1 depth imagery with inf/NaN masking and COLORMAP_TURBO."""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from inspector_sensors.image_utils import decode_image, encode_rgb8


class DepthColorizer(Node):
    """Convert 32FC1 metre depth frames to Turbo-colored rgb8 images."""

    def __init__(self):
        """Initialize parameters, subscriber, and publisher."""
        super().__init__('depth_colorizer')
        self.declare_parameter('input_topic', '/inspector/depth/image_raw')
        self.declare_parameter('output_topic', '/inspector/depth/image_color')
        self.declare_parameter('clip_near_m', 0.2)
        self.declare_parameter('clip_far_m', 12.0)

        in_topic = str(self.get_parameter('input_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)
        self.publisher = self.create_publisher(
            Image, out_topic, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, in_topic, self.image_callback, qos_profile_sensor_data
        )

    def image_callback(self, message: Image) -> None:
        """Mask non-finite deep-space pixels and apply TURBO colormap."""
        try:
            depth = decode_image(message).astype(np.float32)
        except (KeyError, ValueError) as exc:
            self.get_logger().warning(f'Depth decode error: {exc}')
            return

        near_m = float(self.get_parameter('clip_near_m').value)
        far_m = float(self.get_parameter('clip_far_m').value)
        valid = np.isfinite(depth) & (depth >= near_m) & (depth <= far_m)

        span = max(1e-3, far_m - near_m)
        clamped = np.where(valid, depth, near_m)
        norm = np.clip((clamped - near_m) / span, 0.0, 1.0)
        gray_u8 = (norm * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(gray_u8, cv2.COLORMAP_TURBO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb[~valid] = 0
        self.publisher.publish(encode_rgb8(rgb, message.header))


def main(args=None):
    """Run the depth colorizer node."""
    rclpy.init(args=args)
    node = DepthColorizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
