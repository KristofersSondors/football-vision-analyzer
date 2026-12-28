from __future__ import annotations

from football_vision.common.config import DetectorConfig
from football_vision.detection.base import Detector


def create_detector(config: DetectorConfig) -> Detector:
    if config.backend == "demo":
        from football_vision.detection.demo import DemoColorDetector

        return DemoColorDetector()
    if config.backend == "rfdetr":
        from football_vision.detection.rfdetr import RFDETRDetector

        return RFDETRDetector(config)
    raise ValueError(f"Unsupported detector backend: {config.backend}")

