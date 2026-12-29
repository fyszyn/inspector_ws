"""Sample hotspot peak and center temperature from raw thermal frames."""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Temperature
from std_msgs.msg import Float32

from inspector_sensors.image_utils import decode_image


class TempProbeNode(Node):
    """Publish virtual temperature probe readings from /inspector/thermal/image_raw."""

    def __init__(self):
        """Initialize parameters, subscriber, and temperature publishers."""
        super().__init__('temp_probe_node')
        self.declare_parameter('input_topic', '/inspector/thermal/image_raw')
        self.declare_parameter('output_topic', '/inspector/temp_probe')
        self.declare_parameter('resolution', 0.01)
        self.declare_parameter('roi_half_px', 16)

        in_topic = str(self.get_parameter('input_topic').value)
        out_topic = str(self.get_parameter('output_topic').value)
        self.temp_pub = self.create_publisher(Temperature, out_topic, 10)
        self.kelvin_pub = self.create_publisher(
            Float32, '/inspector/temp_probe_kelvin', 10
        )
        self.create_subscription(
            Image, in_topic, self.thermal_callback, qos_profile_sensor_data
        )

    def thermal_callback(self, message: Image) -> None:
        """Compute peak and center-ROI temperature from mono16 Kelvin image."""
        try:
            raw = decode_image(message)
        except (KeyError, ValueError) as exc:
            self.get_logger().warning(f'Temp probe decode error: {exc}')
            return

        resolution = float(self.get_parameter('resolution').value)
        kelvin = (
            raw.astype(np.float32) * resolution
            if np.issubdtype(raw.dtype, np.integer)
            else raw.astype(np.float32)
        )
        if kelvin.size == 0:
            return

        h, w = kelvin.shape
        half = max(1, int(self.get_parameter('roi_half_px').value))
        cy, cx = h // 2, w // 2
        roi = kelvin[max(0, cy - half):min(h, cy + half),
                     max(0, cx - half):min(w, cx + half)]
        peak_k = float(np.max(kelvin))
        center_k = float(np.mean(roi)) if roi.size > 0 else peak_k
        probe_k = max(peak_k, center_k)

        msg = Temperature()
        msg.header = message.header
        msg.temperature = probe_k - 273.15
        msg.variance = float(np.var(roi)) if roi.size > 0 else 0.0
        self.temp_pub.publish(msg)
        self.kelvin_pub.publish(Float32(data=probe_k))


def main(args=None):
    """Run the virtual temperature probe node."""
    rclpy.init(args=args)
    node = TempProbeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
