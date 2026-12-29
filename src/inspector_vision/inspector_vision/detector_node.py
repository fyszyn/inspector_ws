"""Time-synced RGB + Thermal + Depth detector publishing 3D Finding and MarkerArray."""

import json
import math
import os
from pathlib import Path
from typing import Dict, List

import cv2
from inspector_interfaces.msg import Finding, MissionCmd
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from inspector_vision.projector_3d import (
    backproject_pixel,
    robust_depth_sample,
    transform_point_to_world,
)
from inspector_vision.task1_detector import DetectorConfig, Task1DefectDetector


class DetectorNode(Node):
    """Synchronize RGB, thermal, depth, and camera_info and project findings to 3D."""

    SEVERITY_MAP = {
        'hotspot': 3,
        'crack': 2,
        'dent': 1,
    }

    def __init__(self):
        """Initialize ApproximateTimeSynchronizer, tf2, detector, and publishers."""
        super().__init__('detector_node')
        default_weights = (
            Path.home()
            / 'Documents'
            / 'Sat-ops-V2.0'
            / 'data'
            / 'space_inspector_best.pt'
        )
        self.declare_parameter(
            'yolo_weights',
            os.environ.get('SPACE_INSPECTOR_YOLO_WEIGHTS', str(default_weights)),
        )
        self.declare_parameter('hotspot_temp_c', 70.0)
        self.declare_parameter('dent_recess_mm', 14.0)
        self.declare_parameter('thermal_resolution', 0.01)
        self.declare_parameter('sync_slop_s', 0.15)
        self.declare_parameter('dedup_radius_m', 0.45)
        self.declare_parameter('findings_json_path', '')

        cfg = DetectorConfig(
            weights_path=str(self.get_parameter('yolo_weights').value),
            hotspot_temp_c=float(self.get_parameter('hotspot_temp_c').value),
            dent_recess_mm=float(self.get_parameter('dent_recess_mm').value),
        )
        self.detector = Task1DefectDetector(cfg, logger=self.get_logger())
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.panel_id = 'UNKNOWN'
        self.sequence = 0
        self.tracked_findings: List[Dict] = []

        self.finding_pub = self.create_publisher(
            Finding, '/inspector/findings', 20
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, '/inspector/findings_markers', 10
        )

        self.rgb_sub = message_filters.Subscriber(
            self, Image, '/inspector/rgb/image_raw',
            qos_profile=qos_profile_sensor_data,
        )
        self.thermal_sub = message_filters.Subscriber(
            self, Image, '/inspector/thermal/image_raw',
            qos_profile=qos_profile_sensor_data,
        )
        self.depth_sub = message_filters.Subscriber(
            self, Image, '/inspector/depth/image_raw',
            qos_profile=qos_profile_sensor_data,
        )
        self.info_sub = message_filters.Subscriber(
            self, CameraInfo, '/inspector/depth/camera_info',
            qos_profile=qos_profile_sensor_data,
        )

        slop = float(self.get_parameter('sync_slop_s').value)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.thermal_sub, self.depth_sub, self.info_sub],
            queue_size=10,
            slop=slop,
        )
        self.sync.registerCallback(self.synced_callback)

        self.create_subscription(
            MissionCmd, '/mission/state', self.mission_callback, 10
        )

    def mission_callback(self, message: MissionCmd) -> None:
        """Track current target panel from mission state."""
        self.panel_id = (
            message.reason if message.reason else f'WP_{message.waypoint_idx}'
        )

    @staticmethod
    def decode_image(message: Image) -> np.ndarray:
        """Decode ROS Image message into numpy array (RGB uint8 for color)."""
        formats = {
            'rgb8': (np.uint8, 3),
            'bgr8': (np.uint8, 3),
            'rgba8': (np.uint8, 4),
            'bgra8': (np.uint8, 4),
            'mono8': (np.uint8, 1),
            '8uc1': (np.uint8, 1),
            'mono16': (np.uint16, 1),
            '16uc1': (np.uint16, 1),
            '32fc1': (np.float32, 1),
        }
        enc = message.encoding.lower()
        if enc not in formats:
            raise KeyError(f'Unsupported image encoding {message.encoding!r}')
        dtype, channels = formats[enc]
        dtype_obj = np.dtype(dtype)
        if getattr(message, 'is_bigendian', 0):
            dtype_obj = dtype_obj.newbyteorder('>')
        bpp = dtype_obj.itemsize * channels
        row_size = message.width * bpp
        if message.step < row_size or len(message.data) < message.step * message.height:
            raise ValueError('Image buffer shorter than declared dimensions')
        rows = np.frombuffer(message.data, dtype=np.uint8).reshape(
            message.height, message.step
        )[:, :row_size]
        arr = rows.copy().view(dtype_obj).reshape(
            message.height, message.width, channels
        )
        if channels == 1:
            return np.ascontiguousarray(arr[:, :, 0])
        if enc == 'bgr8':
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
        if enc == 'bgra8':
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB))
        if enc == 'rgba8':
            return np.ascontiguousarray(arr[:, :, :3])
        return np.ascontiguousarray(arr)

    def synced_callback(
        self,
        rgb_msg: Image,
        thermal_msg: Image,
        depth_msg: Image,
        info_msg: CameraInfo,
    ) -> None:
        """Detect defects on synchronized frames and project to world XYZ."""
        try:
            rgb_u8 = self.decode_image(rgb_msg)
            therm_raw = self.decode_image(thermal_msg)
            depth_m = self.decode_image(depth_msg).astype(np.float32)
        except (KeyError, ValueError) as exc:
            self.get_logger().warning(f'Image decode error: {exc}')
            return

        res = float(self.get_parameter('thermal_resolution').value)
        if np.issubdtype(therm_raw.dtype, np.integer):
            thermal_c = therm_raw.astype(np.float32) * res - 273.15
        else:
            thermal_c = therm_raw.astype(np.float32) - 273.15

        detections = self.detector.detect(rgb_u8, thermal_c, depth_m)
        if not detections:
            return

        optical_frame = (
            info_msg.header.frame_id
            or depth_msg.header.frame_id
            or 'depth_optical_frame'
        )
        stamp = depth_msg.header.stamp

        for det in detections:
            dx1, dy1, dx2, dy2 = det.bbox_depth
            z_m = robust_depth_sample(depth_m, dx1, dy1, dx2, dy2)
            if z_m is None:
                continue

            u_center = 0.5 * (dx1 + dx2)
            v_center = 0.5 * (dy1 + dy2)
            try:
                p_cam = backproject_pixel(u_center, v_center, z_m, info_msg.k)
            except ValueError:
                continue

            p_world = transform_point_to_world(
                self.tf_buffer, p_cam, optical_frame, stamp, 'world'
            )
            if p_world is None:
                continue

            self.sequence += 1
            severity = self.SEVERITY_MAP.get(det.label, 2)
            fid = f'F-{self.sequence:04d}'

            msg = Finding()
            msg.header.stamp = stamp
            msg.header.frame_id = 'world'
            msg.id = fid
            msg.panel_id = self.panel_id
            msg.kind = det.label
            msg.severity = severity
            msg.confidence = float(det.confidence)
            msg.box_xyxy = [float(v) for v in det.bbox_rgb]
            msg.position_world.x = p_world[0]
            msg.position_world.y = p_world[1]
            msg.position_world.z = p_world[2]
            msg.note = f'{det.source}: {det.note}'
            self.finding_pub.publish(msg)

            self._record_and_publish_markers(msg, stamp)

    def _record_and_publish_markers(self, finding: Finding, stamp) -> None:
        """Cluster repeated detections and publish RViz2 MarkerArray."""
        dedup_r = float(self.get_parameter('dedup_radius_m').value)
        px = finding.position_world.x
        py = finding.position_world.y
        pz = finding.position_world.z

        matched = None
        for entry in self.tracked_findings:
            if entry['kind'] != finding.kind:
                continue
            dist = math.sqrt(
                (entry['xyz'][0] - px) ** 2
                + (entry['xyz'][1] - py) ** 2
                + (entry['xyz'][2] - pz) ** 2
            )
            if dist <= dedup_r:
                matched = entry
                break

        if matched is not None:
            matched['count'] += 1
            n = matched['count']
            matched['xyz'] = [
                (matched['xyz'][0] * (n - 1) + px) / n,
                (matched['xyz'][1] * (n - 1) + py) / n,
                (matched['xyz'][2] * (n - 1) + pz) / n,
            ]
            matched['confidence'] = max(matched['confidence'], finding.confidence)
            matched['severity'] = max(matched['severity'], finding.severity)
        else:
            self.tracked_findings.append({
                'id': finding.id,
                'panel_id': finding.panel_id,
                'kind': finding.kind,
                'severity': int(finding.severity),
                'confidence': float(finding.confidence),
                'xyz': [px, py, pz],
                'position_world': {'x': px, 'y': py, 'z': pz},
                'note': finding.note,
                'count': 1,
            })

        json_path = str(self.get_parameter('findings_json_path').value)
        if json_path:
            try:
                Path(json_path).write_text(
                    json.dumps({'findings': self.tracked_findings}, indent=2),
                    encoding='utf-8',
                )
            except OSError:
                pass

        markers = MarkerArray()
        colors = {
            3: (1.0, 0.22, 0.12, 0.90),
            2: (1.0, 0.65, 0.10, 0.90),
            1: (0.95, 0.88, 0.20, 0.90),
        }
        for idx, entry in enumerate(self.tracked_findings):
            sphere = Marker()
            sphere.header.stamp = stamp
            sphere.header.frame_id = 'world'
            sphere.ns = 'findings'
            sphere.id = idx * 2
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = entry['xyz'][0]
            sphere.pose.position.y = entry['xyz'][1]
            sphere.pose.position.z = entry['xyz'][2]
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = 0.22
            sphere.scale.y = 0.22
            sphere.scale.z = 0.22
            r, g, b, a = colors.get(entry['severity'], (1.0, 0.65, 0.1, 0.9))
            sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = r, g, b, a
            markers.markers.append(sphere)

            label = Marker()
            label.header.stamp = stamp
            label.header.frame_id = 'world'
            label.ns = 'findings_text'
            label.id = idx * 2 + 1
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = entry['xyz'][0]
            label.pose.position.y = entry['xyz'][1]
            label.pose.position.z = entry['xyz'][2] + 0.24
            label.pose.orientation.w = 1.0
            label.scale.z = 0.14
            label.color.r, label.color.g, label.color.b, label.color.a = 1.0, 1.0, 1.0, 0.95
            label.text = f"{entry['kind']} ({entry['confidence']:.2f})"
            markers.markers.append(label)

        self.marker_pub.publish(markers)


def main(args=None):
    """Run the time-synced 3D detector node."""
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
