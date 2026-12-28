from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.schemas import VideoMetadata


@dataclass(frozen=True, slots=True)
class FramePacket:
    frame_index: int
    timestamp_seconds: float
    image: np.ndarray


def _open_capture(path: str | Path) -> cv2.VideoCapture:
    video_path = Path(path).expanduser().resolve()
    if not video_path.is_file():
        raise ValueError(f"Video file does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not open video: {video_path}")
    return capture


def probe_video(path: str | Path) -> VideoMetadata:
    video_path = Path(path).expanduser().resolve()
    capture = _open_capture(video_path)
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_value >> (8 * index)) & 0xFF) for index in range(4))
    finally:
        capture.release()

    if width <= 0 or height <= 0:
        raise ValueError("Video reports invalid frame dimensions")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video reports an invalid or missing frame rate")
    duration = frame_count / fps if frame_count > 0 else 0.0
    return VideoMetadata(
        path=str(video_path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration,
        codec=codec.strip("\x00"),
    )


def iter_video_frames(
    path: str | Path,
    *,
    every_n_frames: int = 1,
    max_frames: int | None = None,
) -> Iterator[FramePacket]:
    if every_n_frames < 1:
        raise ValueError("every_n_frames must be at least 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    capture = _open_capture(path)
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_index = 0
    yielded = 0
    try:
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Video reports an invalid or missing frame rate")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % every_n_frames == 0:
                timestamp = frame_index / source_fps
                yield FramePacket(frame_index, timestamp, frame)
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            frame_index += 1
    finally:
        capture.release()
