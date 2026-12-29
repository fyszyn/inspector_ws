"""Unit tests for inspector_control quaternion wrench rotation."""

import math

from inspector_control.quaternion_utils import (
    quat_error_body,
    rotate_vector_by_quaternion,
    rotate_vector_inverse,
)


def test_body_to_world_90deg_yaw():
    """Verify +X body force rotates to +Y world force when yawed +90 deg."""
    yaw = math.pi / 2.0
    q_90 = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
    fx, fy, fz = rotate_vector_by_quaternion((10.0, 0.0, 0.0), q_90)
    assert abs(fx - 0.0) < 1e-6
    assert abs(fy - 10.0) < 1e-6
    assert abs(fz - 0.0) < 1e-6

    bx, by, bz = rotate_vector_inverse((fx, fy, fz), q_90)
    assert abs(bx - 10.0) < 1e-6
    assert abs(by - 0.0) < 1e-6
    assert abs(bz - 0.0) < 1e-6


def test_quat_error_body_sign():
    """Verify yaw error sign drives positive Z torque when target > current."""
    q_curr = (0.0, 0.0, 0.0, 1.0)
    yaw = 0.2
    q_tgt = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
    ex, ey, ez = quat_error_body(q_curr, q_tgt)
    assert abs(ex) < 1e-6
    assert abs(ey) < 1e-6
    assert ez > 0.19
