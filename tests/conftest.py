from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 90),
    )
    if not writer.isOpened():
        pytest.skip("The test environment cannot create an MJPG fixture")
    for frame_index in range(12):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[:, :] = (30, 100, 30)
        x = 10 + frame_index * 4
        cv2.rectangle(frame, (x, 25), (x + 12, 55), (0, 0, 255), -1)
        writer.write(frame)
    writer.release()
    return path

