"""Lossless raw detection-cache reader: thresholds belong to explicit callers."""

import json
from pathlib import Path

from football_vision.common.schemas import Detection


def read_detection_batches(path: Path):
    batches, identifiers = {}, set()
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        frame = row["frame_index"]
        if type(frame) is not int or frame < 0 or frame in batches:
            raise ValueError("Raw detection-cache frames must be unique nonnegative integers")
        if batches and frame <= next(reversed(batches)):
            raise ValueError("Raw detection-cache frames must increase")
        detections = [Detection.from_dict(d) for d in row["detections"]]
        if any(d.frame_index != frame or d.track_id is not None for d in detections):
            raise ValueError("Expected raw, frame-aligned detector observations")
        if len({d.timestamp_seconds for d in detections}) > 1:
            raise ValueError("Raw observations disagree on source time")
        for d in detections:
            if d.detection_id in identifiers:
                raise ValueError("Repeated source detector observation")
            identifiers.add(d.detection_id)
        batches[frame] = detections
    return batches
