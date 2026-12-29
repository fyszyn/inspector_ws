"""Pinhole 3D back-projection and tf2 world-frame transform utilities."""

from typing import Optional, Sequence, Tuple

from geometry_msgs.msg import PointStamped
import numpy as np
from rclpy.duration import Duration
from rclpy.time import Time
import tf2_geometry_msgs  # noqa: F401 - registers PointStamped with tf2_ros


def robust_depth_sample(
    depth_m: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    clip_near: float = 0.2,
    clip_far: float = 12.0,
) -> Optional[float]:
    """Sample median valid depth in the central ROI to avoid edge background leaks."""
    h, w = depth_m.shape
    cx1 = max(0, min(w - 1, int(x1)))
    cy1 = max(0, min(h - 1, int(y1)))
    cx2 = max(cx1 + 1, min(w, int(x2)))
    cy2 = max(cy1 + 1, min(h, int(y2)))

    bw = cx2 - cx1
    bh = cy2 - cy1
    mx = max(0, bw // 4)
    my = max(0, bh // 4)
    rx1, rx2 = cx1 + mx, max(cx1 + mx + 1, cx2 - mx)
    ry1, ry2 = cy1 + my, max(cy1 + my + 1, cy2 - my)

    roi = depth_m[ry1:ry2, rx1:rx2]
    valid = roi[np.isfinite(roi) & (roi >= clip_near) & (roi <= clip_far)]
    if valid.size == 0:
        full_roi = depth_m[cy1:cy2, cx1:cx2]
        valid = full_roi[
            np.isfinite(full_roi) & (full_roi >= clip_near) & (full_roi <= clip_far)
        ]
    if valid.size == 0:
        return None
    # 35th percentile rejects far background leaks behind panel edges
    return float(np.percentile(valid, 35.0))


def backproject_pixel(
    u: float,
    v: float,
    z_m: float,
    k_matrix: Sequence[float],
) -> Tuple[float, float, float]:
    """Back-project pixel (u, v) + depth Z (m) into camera optical frame (X, Y, Z)."""
    fx = float(k_matrix[0])
    cx = float(k_matrix[2])
    fy = float(k_matrix[4])
    cy = float(k_matrix[5])
    if abs(fx) < 1e-6 or abs(fy) < 1e-6:
        raise ValueError('Invalid CameraInfo intrinsics (fx or fy is zero)')
    x_cam = (float(u) - cx) * float(z_m) / fx
    y_cam = (float(v) - cy) * float(z_m) / fy
    return (x_cam, y_cam, float(z_m))


def transform_point_to_world(
    tf_buffer,
    point_cam: Tuple[float, float, float],
    source_frame: str,
    stamp,
    target_frame: str = 'world',
) -> Optional[Tuple[float, float, float]]:
    """Transform a 3D optical-frame point into world coordinates using tf2."""
    pt = PointStamped()
    pt.header.frame_id = source_frame
    pt.header.stamp = stamp
    pt.point.x = float(point_cam[0])
    pt.point.y = float(point_cam[1])
    pt.point.z = float(point_cam[2])

    try:
        transformed = tf_buffer.transform(
            pt, target_frame, timeout=Duration(seconds=0.05)
        )
    except Exception:
        try:
            pt.header.stamp = Time().to_msg()
            transformed = tf_buffer.transform(
                pt, target_frame, timeout=Duration(seconds=0.05)
            )
        except Exception:
            return None

    return (
        float(transformed.point.x),
        float(transformed.point.y),
        float(transformed.point.z),
    )
