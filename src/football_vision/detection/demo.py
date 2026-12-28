from __future__ import annotations

import cv2
import numpy as np

from football_vision.common.schemas import BoundingBox, Detection


class DemoColorDetector:
    """Deterministic red-shape detector for smoke tests, never for research results."""

    @property
    def name(self) -> str:
        return "demo-color-detector"

    def detect(
        self, frame: np.ndarray, *, frame_index: int, timestamp_seconds: float
    ) -> list[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        upper_red = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(lower_red, upper_red)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for index, contour in enumerate(sorted(contours, key=lambda item: cv2.boundingRect(item)[0])):
            x, y, width, height = cv2.boundingRect(contour)
            if width * height < 25:
                continue
            detections.append(
                Detection(
                    detection_id=f"f{frame_index:08d}-d{index:03d}",
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    label="demo-object",
                    confidence=1.0,
                    bbox=BoundingBox(float(x), float(y), float(x + width), float(y + height)),
                    source_class_id=0,
                )
            )
        return detections

