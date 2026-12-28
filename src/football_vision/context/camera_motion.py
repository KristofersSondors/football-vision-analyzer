from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from trackers import CoordinatesTransformation, IdentityTransformation, MotionEstimator


class SceneCutDetector:
    """Conservative per-frame cut signal shared by tracking and rendering."""

    def __init__(self, threshold: float) -> None:
        self._threshold = threshold
        self._previous: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> bool:
        thumbnail = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
        cut = self._previous is not None and float(
            np.mean(cv2.absdiff(self._previous, gray))
        ) >= self._threshold
        self._previous = gray
        return cut


@dataclass(frozen=True, slots=True)
class MotionUpdate:
    transformation: CoordinatesTransformation
    scene_cut: bool


class CameraMotionCompensator:
    """Estimate camera motion and re-baseline safely after probable cuts."""

    def __init__(self, *, max_points: int, scene_cut_threshold: float) -> None:
        self._estimator = MotionEstimator(max_points=max_points)
        self._scene_cut_threshold = scene_cut_threshold
        self._previous_thumbnail: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> MotionUpdate:
        thumbnail = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
        scene_cut = False
        if self._previous_thumbnail is not None:
            difference = float(np.mean(cv2.absdiff(self._previous_thumbnail, gray)))
            scene_cut = difference >= self._scene_cut_threshold
        self._previous_thumbnail = gray

        if scene_cut:
            self._estimator.reset()
            self._estimator.update(frame)
            return MotionUpdate(IdentityTransformation(), True)
        return MotionUpdate(self._estimator.update(frame), False)
