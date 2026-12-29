"""Unit tests for inspector_sensors colorizers and LoS geometry."""

import numpy as np
from sensor_msgs.msg import Image

from inspector_sensors.comms_node import segment_intersects_aabb
from inspector_sensors.image_utils import decode_image, encode_rgb8


def test_encode_decode_rgb8_roundtrip():
    """Verify encode_rgb8 and decode_image preserve shape and pixel values."""
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    img[10, 15] = [255, 128, 10]
    msg = Image()
    out = encode_rgb8(img, msg.header)
    decoded = decode_image(out)
    assert decoded.shape == (24, 32, 3)
    assert tuple(decoded[10, 15]) == (255, 128, 10)


def test_comms_ray_aabb_occlusion():
    """Verify line-of-sight intersection detects satellite bus occlusion."""
    bus_min = (-0.8, -0.8, -0.8)
    bus_max = (0.8, 0.8, 0.8)
    # Through the bus from +X to -X
    assert segment_intersects_aabb((2.5, 0.0, 0.0), (-6.0, 0.0, 0.0), bus_min, bus_max)
    # Clear above the bus
    assert not segment_intersects_aabb((2.5, 0.0, 2.0), (-6.0, 0.0, 2.0), bus_min, bus_max)
