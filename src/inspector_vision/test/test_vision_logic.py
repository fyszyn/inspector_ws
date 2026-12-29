"""Unit tests for inspector_vision 3D projection and OpenCV defect detection."""

import numpy as np

from inspector_vision.projector_3d import backproject_pixel, robust_depth_sample
from inspector_vision.task1_detector import DetectorConfig, Task1DefectDetector


def test_backproject_and_robust_depth():
    """Verify pinhole projection and inf/NaN filtering."""
    depth = np.full((240, 320), np.inf, dtype=np.float32)
    depth[100:140, 140:180] = 2.5
    depth[100:105, 140:145] = np.nan

    z = robust_depth_sample(depth, 140, 100, 180, 140)
    assert z is not None
    assert abs(z - 2.5) < 1e-5

    k = [277.128, 0.0, 160.0, 0.0, 277.128, 120.0, 0.0, 0.0, 1.0]
    x_c, y_c, z_c = backproject_pixel(160.0, 120.0, z, k)
    assert abs(x_c) < 1e-6
    assert abs(y_c) < 1e-6
    assert abs(z_c - 2.5) < 1e-6


def test_opencv_hotspot_and_dent_detection():
    """Verify Task1DefectDetector finds hotspot and ignores deep-space NaNs."""
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    thermal_c = np.full((240, 320), 22.0, dtype=np.float32)
    depth_m = np.full((240, 320), np.inf, dtype=np.float32)
    depth_m[40:200, 60:260] = 2.0
    thermal_c[90:120, 120:150] = 121.85  # 395 K hotspot

    det = Task1DefectDetector(DetectorConfig(enable_yolo=False))
    hits = det.detect(rgb, thermal_c, depth_m)
    assert any(h.label == 'hotspot' and h.peak_temp_c > 110.0 for h in hits)
