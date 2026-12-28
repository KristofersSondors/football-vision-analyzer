from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from football_vision.common.config import GlobalAnalysisConfig
from football_vision.common.schemas import VideoMetadata


def _frame_statistics(frame: np.ndarray) -> tuple[float, float, np.ndarray]:
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    pitch_like = (
        (hue >= 10)
        & (hue <= 110)
        & (saturation >= 20)
        & (value >= 25)
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(np.mean(pitch_like)), float(np.mean(value)), gray


def profile_video(
    path: str | Path,
    metadata: VideoMetadata,
    config: GlobalAnalysisConfig,
) -> dict[str, Any]:
    """Scan samples across the complete source before expensive inference."""
    capture = cv2.VideoCapture(str(Path(path).resolve()))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video for global analysis: {path}")

    sample_step = max(1, round(metadata.fps / config.scan_fps))
    requested_indices = range(0, metadata.frame_count, sample_step)
    sample_indices = (
        np.linspace(0, metadata.frame_count - 1, config.maximum_samples, dtype=np.int64)
        if len(requested_indices) > config.maximum_samples
        else requested_indices
    )
    decoded_indices: list[int] = []
    grass_fractions: list[float] = []
    brightness_values: list[float] = []
    scene_cut_timestamps: list[float] = []
    previous_gray: np.ndarray | None = None

    try:
        for frame_index in sample_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                continue
            decoded_indices.append(int(frame_index))
            grass_fraction, brightness, gray = _frame_statistics(frame)
            grass_fractions.append(grass_fraction)
            brightness_values.append(brightness)
            if previous_gray is not None:
                difference = float(np.mean(cv2.absdiff(previous_gray, gray)))
                if difference >= config.scene_cut_threshold:
                    scene_cut_timestamps.append(frame_index / metadata.fps)
            previous_gray = gray
    finally:
        capture.release()

    scanned = len(grass_fractions)
    if scanned == 0:
        raise RuntimeError("Global analysis could not decode any sampled frames")

    grass = np.asarray(grass_fractions)
    brightness = np.asarray(brightness_values)
    return {
        "schema_version": "1.0",
        "method": "uniform-whole-video-scan-v2",
        "requested_scan_fps": config.scan_fps,
        "sample_step_frames": sample_step,
        "sample_step_frames_is_requested": True,
        "effective_sample_spacing_frames": [
            right - left for left, right in pairwise(decoded_indices)
        ],
        "scanned_samples": scanned,
        "requested_samples": len(sample_indices),
        "failed_samples": len(sample_indices) - scanned,
        "sampled_frame_indices": decoded_indices,
        "sampling_budget_limited": len(requested_indices) > config.maximum_samples,
        "covered_duration_seconds": decoded_indices[-1] / metadata.fps,
        "pitch_like_frame_fraction": float(np.mean(grass >= 0.20)),
        "grass_pixel_fraction_mean": float(np.mean(grass)),
        "brightness_mean": float(np.mean(brightness)),
        "brightness_p10": float(np.percentile(brightness, 10)),
        "brightness_p90": float(np.percentile(brightness, 90)),
        "candidate_scene_cuts_seconds": scene_cut_timestamps,
        "truncated": scanned != len(sample_indices),
    }
