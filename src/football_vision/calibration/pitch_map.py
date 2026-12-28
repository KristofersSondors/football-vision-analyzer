"""Explicit, segment-scoped image-to-pitch calibration (not turf segmentation)."""

from __future__ import annotations

import cv2
import numpy as np


def fit_pitch_map(image_points: list, pitch_points: list) -> np.ndarray:
    source = np.asarray(image_points, dtype=np.float64)
    target = np.asarray(pitch_points, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("Choose corresponding image and pitch points")
    if len(source) < 4 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("At least four finite point pairs are required")
    if np.any(target < 0) or np.any(target > [105, 68]):
        raise ValueError("Pitch points must be inside 105 by 68 metres")
    for points in (source, target):
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Repeated landmarks cannot calibrate a pitch")
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError("Landmarks must not all lie on one line")
    matrix, _ = cv2.findHomography(source, target, method=0)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Degenerate calibration; choose spread-out landmarks")
    projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    if np.max(np.linalg.norm(projected - target, axis=1)) > 2:
        raise ValueError("Landmarks disagree by over two metres; check correspondences")
    return matrix


def project_record(record: dict, matrix: np.ndarray) -> dict | None:
    """Project only accepted observations; never fill absent/off-camera players."""
    ball = record.get("label") == "ball"
    if record.get("label") not in {"player", "ball", "goalkeeper"}:
        return None
    if not record.get("field_filter_accepted", True):
        return None
    if record.get("participant_status") == "off_field":
        return None
    if not ball and record.get("role") not in {None, "player", "goalkeeper"}:
        return None
    if not ball and record.get("track_id") is None:
        return None
    box = record["bbox"]
    x = (box["x1"] + box["x2"]) / 2
    y = (box["y1"] + box["y2"]) / 2 if ball else box["y2"]
    vector = matrix @ np.array([x, y, 1.0])
    if not np.isfinite(vector).all() or abs(vector[2]) < 1e-9:
        return None
    px, py = vector[:2] / vector[2]
    if not (0 <= px <= 105 and 0 <= py <= 68):
        return None  # Do not clamp sideline people onto the pitch.
    return {
        "x": float(px),
        "y": float(py),
        "label": record["label"],
        "track_id": record.get("track_id"),
        "team": record.get("team_label", "unknown"),
        "role": record.get("role", "player"),
        "confidence": record["confidence"],
        "position_kind": "ground_plane_projection",
    }
