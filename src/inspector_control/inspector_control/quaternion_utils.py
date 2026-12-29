"""Quaternion rotation helpers for body-to-world wrench transforms."""

import math
from typing import Tuple


def normalize_quaternion(
    qx: float, qy: float, qz: float, qw: float
) -> Tuple[float, float, float, float]:
    """Return unit quaternion (x, y, z, w), defaulting to identity if degenerate."""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / norm
    return (qx * inv, qy * inv, qz * inv, qw * inv)


def rotate_vector_by_quaternion(
    vec: Tuple[float, float, float],
    quat: Tuple[float, float, float, float],
) -> Tuple[float, float, float]:
    """Rotate 3D vector by quaternion q (body frame -> world frame)."""
    qx, qy, qz, qw = normalize_quaternion(*quat)
    vx, vy, vz = vec
    # t = 2 * cross(q_vec, v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    # v' = v + qw * t + cross(q_vec, t)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return (rx, ry, rz)


def rotate_vector_inverse(
    vec: Tuple[float, float, float],
    quat: Tuple[float, float, float, float],
) -> Tuple[float, float, float]:
    """Rotate 3D vector by conjugate q^-1 (world frame -> body frame)."""
    qx, qy, qz, qw = normalize_quaternion(*quat)
    return rotate_vector_by_quaternion(vec, (-qx, -qy, -qz, qw))


def quat_error_body(
    q_curr: Tuple[float, float, float, float],
    q_target: Tuple[float, float, float, float],
) -> Tuple[float, float, float]:
    """Compute body-frame 3D orientation error vector from q_curr to q_target."""
    cx, cy, cz, cw = normalize_quaternion(*q_curr)
    tx, ty, tz, tw = normalize_quaternion(*q_target)
    # q_err = q_curr^-1 * q_target (with q_curr^-1 = (-cx, -cy, -cz, cw))
    ix, iy, iz, iw = -cx, -cy, -cz, cw
    ex = iw * tx + ix * tw + iy * tz - iz * ty
    ey = iw * ty - ix * tz + iy * tw + iz * tx
    ez = iw * tz + ix * ty - iy * tx + iz * tw
    ew = iw * tw - ix * tx - iy * ty - iz * tz
    if ew < 0.0:
        ex, ey, ez = -ex, -ey, -ez
    return (2.0 * ex, 2.0 * ey, 2.0 * ez)
