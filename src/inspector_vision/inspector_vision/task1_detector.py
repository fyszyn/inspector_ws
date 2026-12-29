"""Task 1 hybrid OpenCV + YOLO11n defect detector adapted for Gazebo imagery."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

CLASS_NAMES = {
    0: 'clean',
    1: 'crack',
    2: 'hotspot',
    3: 'dent',
}


@dataclass
class DetectorConfig:
    """Configuration thresholds for OpenCV physics detectors and YOLO11n."""

    weights_path: str = ''
    enable_yolo: bool = True
    yolo_conf: float = 0.35
    yolo_iou: float = 0.45
    hotspot_temp_c: float = 70.0
    dent_recess_mm: float = 14.0
    dent_blur_ksize: int = 21
    crack_contrast_min: int = 28
    crack_dark_max: int = 85
    crack_min_aspect: float = 2.0
    min_contour_area_px: int = 16
    fusion_iou_thresh: float = 0.30


@dataclass
class RawDetection:
    """2D detection result in aligned sensor coordinates."""

    class_id: int
    label: str
    confidence: float
    source: str
    bbox_depth: Tuple[int, int, int, int]
    bbox_rgb: Tuple[int, int, int, int]
    peak_temp_c: float
    note: str


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Compute bounding-box intersection-over-union."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / float(union) if union > 0 else 0.0


class Task1DefectDetector:
    """Hybrid OpenCV + optional YOLO11n detector reusing Task 1 logic."""

    def __init__(self, config: Optional[DetectorConfig] = None, logger=None) -> None:
        """Initialize OpenCV parameters and load YOLO weights if available."""
        self.cfg = config or DetectorConfig()
        self.logger = logger
        self.yolo_model = None
        self.yolo_active = False
        if self.cfg.enable_yolo and self.cfg.weights_path:
            self._try_load_yolo(self.cfg.weights_path)

    def _log(self, level: str, msg: str) -> None:
        if self.logger is not None:
            getattr(self.logger, level)(msg)

    def _try_load_yolo(self, weights_path: str) -> None:
        path = Path(weights_path).expanduser()
        if not path.is_file():
            self._log('info', f'YOLO weights not found at {path}; OpenCV-only mode')
            return
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(str(path))
            self.yolo_active = True
            self._log('info', f'Loaded Task 1 YOLO weights from {path}')
        except Exception as exc:
            self._log('warning', f'YOLO unavailable ({exc}); OpenCV-only mode')

    def detect(
        self,
        rgb_u8: np.ndarray,
        thermal_c: np.ndarray,
        depth_m: np.ndarray,
    ) -> List[RawDetection]:
        """Run OpenCV multi-modal detectors + optional YOLO and fuse results."""
        cv_hits = self._detect_opencv(rgb_u8, thermal_c, depth_m)
        yolo_hits = (
            self._detect_yolo(rgb_u8, thermal_c, depth_m.shape)
            if self.yolo_active
            else []
        )
        return self._fuse(cv_hits, yolo_hits)

    @staticmethod
    def _scale_box(
        box: Tuple[int, int, int, int],
        src_shape: Tuple[int, int],
        dst_shape: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        sh, sw = src_shape
        dh, dw = dst_shape
        sx = dw / float(max(1, sw))
        sy = dh / float(max(1, sh))
        return (
            int(round(box[0] * sx)),
            int(round(box[1] * sy)),
            int(round(box[2] * sx)),
            int(round(box[3] * sy)),
        )

    def _detect_opencv(
        self,
        rgb_u8: np.ndarray,
        thermal_c: np.ndarray,
        depth_m: np.ndarray,
    ) -> List[RawDetection]:
        dh, dw = depth_m.shape
        rh, rw = rgb_u8.shape[:2]
        findings: List[RawDetection] = []

        valid_depth = np.isfinite(depth_m) & (depth_m >= 0.2) & (depth_m <= 12.0)
        raw_hull = valid_depth.astype(np.uint8) * 255
        if int(raw_hull.sum()) == 0:
            return findings

        hull_inner = cv2.erode(raw_hull, np.ones((7, 7), dtype=np.uint8), iterations=1)
        kernel3 = np.ones((3, 3), dtype=np.uint8)

        # Resize thermal to depth dimensions if needed
        if thermal_c.shape != (dh, dw):
            therm = cv2.resize(thermal_c, (dw, dh), interpolation=cv2.INTER_LINEAR)
        else:
            therm = thermal_c

        # 1) HOTSPOT (class 2) — works in sunlight AND deep shadow
        hotspot_mask = (
            (therm >= self.cfg.hotspot_temp_c) & (raw_hull > 0)
        ).astype(np.uint8) * 255
        hotspot_mask = cv2.morphologyEx(hotspot_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(
            hotspot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            if cv2.contourArea(cnt) < self.cfg.min_contour_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            roi_max = float(np.max(therm[y:y + bh, x:x + bw]))
            conf = min(0.99, 0.58 + (roi_max - self.cfg.hotspot_temp_c) / 60.0)
            box_d = (x, y, x + bw, y + bh)
            findings.append(RawDetection(
                class_id=2,
                label='hotspot',
                confidence=round(conf, 4),
                source='opencv',
                bbox_depth=box_d,
                bbox_rgb=self._scale_box(box_d, (dh, dw), (rh, rw)),
                peak_temp_c=round(roi_max, 2),
                note=f'Thermal peak {roi_max:.1f} C >= {self.cfg.hotspot_temp_c:.1f} C',
            ))

        # 2) DENT (class 3) — local depth recess relative to surrounding hull (mm)
        depth_mm = np.where(valid_depth, depth_m * 1000.0, 0.0).astype(np.float32)
        ksize = self.cfg.dent_blur_ksize | 1
        valid_f = valid_depth.astype(np.float32)
        denom = cv2.GaussianBlur(valid_f, (ksize, ksize), 0.0)
        numer = cv2.GaussianBlur(depth_mm, (ksize, ksize), 0.0)
        baseline = np.where(denom > 1e-4, numer / np.maximum(denom, 1e-4), 0.0)
        recess_mm = depth_mm - baseline
        dent_mask = (
            (recess_mm >= self.cfg.dent_recess_mm) & (hull_inner > 0)
        ).astype(np.uint8) * 255
        dent_mask = cv2.morphologyEx(dent_mask, cv2.MORPH_OPEN, kernel3)
        dent_mask = cv2.morphologyEx(dent_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(
            dent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            if cv2.contourArea(cnt) < self.cfg.min_contour_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect > 2.4:
                continue
            peak_rec = float(np.max(recess_mm[y:y + bh, x:x + bw]))
            conf = min(0.95, 0.52 + (peak_rec - self.cfg.dent_recess_mm) / 55.0)
            box_d = (x, y, x + bw, y + bh)
            roi_t = float(np.max(therm[y:y + bh, x:x + bw]))
            findings.append(RawDetection(
                class_id=3,
                label='dent',
                confidence=round(conf, 4),
                source='opencv',
                bbox_depth=box_d,
                bbox_rgb=self._scale_box(box_d, (dh, dw), (rh, rw)),
                peak_temp_c=round(roi_t, 2),
                note=f'Depth recess {peak_rec:.1f} mm',
            ))

        # 3) CRACK (class 1) — local dark fissure contrast inside eroded hull mask
        rgb_small = cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY)
        local_bg = cv2.medianBlur(gray, 15)
        dark_drop = cv2.subtract(local_bg, gray)
        crack_mask = (
            (dark_drop >= self.cfg.crack_contrast_min)
            & (gray <= self.cfg.crack_dark_max)
            & (hull_inner > 0)
        ).astype(np.uint8) * 255
        crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(
            crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_contour_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect < self.cfg.crack_min_aspect:
                continue
            conf = min(0.92, 0.50 + min(0.40, area / 400.0))
            box_d = (x, y, x + bw, y + bh)
            roi_t = float(np.max(therm[y:y + bh, x:x + bw]))
            findings.append(RawDetection(
                class_id=1,
                label='crack',
                confidence=round(conf, 4),
                source='opencv',
                bbox_depth=box_d,
                bbox_rgb=self._scale_box(box_d, (dh, dw), (rh, rw)),
                peak_temp_c=round(roi_t, 2),
                note='OpenCV local-contrast crack fissure',
            ))

        return findings

    def _detect_yolo(
        self,
        rgb_u8: np.ndarray,
        thermal_c: np.ndarray,
        depth_shape: Tuple[int, int],
    ) -> List[RawDetection]:
        assert self.yolo_model is not None
        rh, rw = rgb_u8.shape[:2]
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        results = self.yolo_model.predict(
            source=bgr,
            conf=self.cfg.yolo_conf,
            iou=self.cfg.yolo_iou,
            verbose=False,
        )
        detections: List[RawDetection] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id == 0:
                    continue
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                box_rgb = (
                    max(0, x1),
                    max(0, y1),
                    min(rw, max(x1 + 1, x2)),
                    min(rh, max(y1 + 1, y2)),
                )
                box_d = self._scale_box(box_rgb, (rh, rw), depth_shape)
                dx1, dy1, dx2, dy2 = box_d
                th, tw = thermal_c.shape
                roi_t = float(np.max(
                    thermal_c[max(0, dy1):min(th, max(dy1 + 1, dy2)),
                              max(0, dx1):min(tw, max(dx1 + 1, dx2))]
                )) if thermal_c.size > 0 else 0.0
                detections.append(RawDetection(
                    class_id=cls_id,
                    label=CLASS_NAMES.get(cls_id, f'class_{cls_id}'),
                    confidence=round(conf, 4),
                    source='yolo',
                    bbox_depth=box_d,
                    bbox_rgb=box_rgb,
                    peak_temp_c=round(roi_t, 2),
                    note='YOLO11n detection',
                ))
        return detections

    def _fuse(
        self,
        cv_hits: List[RawDetection],
        yolo_hits: List[RawDetection],
    ) -> List[RawDetection]:
        if not yolo_hits:
            return cv_hits
        used_cv = set()
        merged: List[RawDetection] = []
        for yh in yolo_hits:
            best_idx = -1
            best_iou = 0.0
            for idx, ch in enumerate(cv_hits):
                if idx in used_cv or ch.class_id != yh.class_id:
                    continue
                iou = bbox_iou(yh.bbox_depth, ch.bbox_depth)
                if iou >= self.cfg.fusion_iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                ch = cv_hits[best_idx]
                used_cv.add(best_idx)
                merged.append(RawDetection(
                    class_id=yh.class_id,
                    label=yh.label,
                    confidence=round(min(0.99, max(yh.confidence, ch.confidence) + 0.05), 4),
                    source='fused',
                    bbox_depth=ch.bbox_depth,
                    bbox_rgb=yh.bbox_rgb,
                    peak_temp_c=max(yh.peak_temp_c, ch.peak_temp_c),
                    note=f'Fused YOLO+OpenCV ({ch.note})',
                ))
            else:
                merged.append(yh)
        for idx, ch in enumerate(cv_hits):
            if idx not in used_cv:
                merged.append(ch)
        return merged
