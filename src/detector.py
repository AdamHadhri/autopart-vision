"""Stage 1: YOLOv8 vehicle localization and OOD energy-based confidence check."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Keep Ultralytics config inside the workspace so sandboxed runs never fail
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".yolo_config").resolve()))

# COCO vehicle class IDs: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASS_IDS = {2, 3, 5, 7}


@dataclass
class DetectionResult:
    cropped_image: Image.Image
    annotated_image: Image.Image
    vehicle_detected: bool
    bbox: Optional[Tuple[int, int, int, int]]
    detector_conf: float
    detector_label: str
    status_message: str


class VehicleDetector:
    """Lightweight YOLOv8 vehicle localizer with graceful offline fallback."""

    def __init__(self, weights_path: str = "yolov8n.pt", conf_threshold: float = 0.25) -> None:
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self._model = None
        self._load_error: Optional[str] = None

    def _lazy_load(self) -> None:
        if self._model is not None or self._load_error is not None:
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.weights_path)
        except Exception as exc:
            self._load_error = str(exc)

    def detect_and_crop(self, image: Image.Image, pad_ratio: float = 0.05) -> DetectionResult:
        """Detect the primary vehicle, crop tightly with small margin, and annotate."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        self._lazy_load()

        if self._model is None:
            return DetectionResult(
                cropped_image=rgb,
                annotated_image=rgb,
                vehicle_detected=True,
                bbox=(0, 0, w, h),
                detector_conf=1.0,
                detector_label="fallback_full_frame",
                status_message=f"YOLOv8 unavailable ({self._load_error}); using full frame.",
            )

        try:
            results = self._model.predict(rgb, conf=self.conf_threshold, verbose=False)
            best_box = None
            best_score = -1.0
            best_label = "vehicle"

            for res in results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    cls_id = int(box.cls.item())
                    if cls_id not in VEHICLE_CLASS_IDS:
                        continue
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    area_frac = ((x2 - x1) * (y2 - y1)) / max(w * h, 1)
                    score = conf * (0.5 + 0.5 * area_frac)
                    if score > best_score:
                        best_score = score
                        best_box = (x1, y1, x2, y2, conf)
                        best_label = res.names.get(cls_id, "vehicle")

            if best_box is None:
                return DetectionResult(
                    cropped_image=rgb,
                    annotated_image=rgb,
                    vehicle_detected=False,
                    bbox=None,
                    detector_conf=0.0,
                    detector_label="none",
                    status_message="No vehicle detected by YOLOv8 (possible non-vehicle upload).",
                )

            x1, y1, x2, y2, conf = best_box
            bw, bh = x2 - x1, y2 - y1
            px1 = max(0, int(x1 - bw * pad_ratio))
            py1 = max(0, int(y1 - bh * pad_ratio))
            px2 = min(w, int(x2 + bw * pad_ratio))
            py2 = min(h, int(y2 + bh * pad_ratio))

            cropped = rgb.crop((px1, py1, px2, py2))
            annotated = rgb.copy()
            draw = ImageDraw.Draw(annotated)
            draw.rectangle([px1, py1, px2, py2], outline="#00E676", width=max(2, int(min(w, h) * 0.008)))
            draw.text((px1 + 6, max(4, py1 + 6)), f"{best_label} {conf:.2f}", fill="#00E676")

            return DetectionResult(
                cropped_image=cropped,
                annotated_image=annotated,
                vehicle_detected=True,
                bbox=(px1, py1, px2, py2),
                detector_conf=conf,
                detector_label=best_label,
                status_message=f"YOLOv8 localized {best_label} ({conf:.1%} conf).",
            )
        except Exception as exc:
            return DetectionResult(
                cropped_image=rgb,
                annotated_image=rgb,
                vehicle_detected=True,
                bbox=(0, 0, w, h),
                detector_conf=1.0,
                detector_label="fallback_error",
                status_message=f"Detector runtime fallback ({exc}); using full frame.",
            )


def evaluate_ood_status(
    energy_score: float,
    max_model_prob: float,
    vehicle_detected: bool,
    energy_threshold: float = -2.0,
    min_prob_threshold: float = 0.25,
) -> Tuple[bool, str]:
    """Flag non-vehicle or unsupported-make uploads before catalog lookup."""
    if not vehicle_detected:
        return True, "OOD Flag: No vehicle detected in frame."
    if energy_score > energy_threshold or max_model_prob < min_prob_threshold:
        return (
            True,
            f"OOD Warning: Low in-distribution confidence (Energy={energy_score:.2f}, "
            f"Top-1={max_model_prob:.1%}). Vehicle may be an unsupported make or heavily occluded.",
        )
    return False, f"In-Distribution VW Vehicle (Energy={energy_score:.2f}, Top-1={max_model_prob:.1%})."
