"""Conservative, explicitly non-observed ball positions between two sightings."""

from __future__ import annotations

from itertools import pairwise
from math import hypot
from typing import Any, Mapping, Sequence


def bounded_ball_estimates(
    observations: Sequence[Mapping[str, Any]],
    *,
    frame_width: int,
    frame_height: int,
    maximum_missing_frames: int = 4,
    maximum_speed_pixels_per_frame: float = 80.0,
    cut_frame_indices: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Interpolate only short, same-track gaps; never claim pixel observation.

    Estimates are display-only. They use ``label='ball_estimate'`` and
    ``observed=False`` so detection metrics and training exports cannot mistake
    them for actual ball detections.
    """
    if frame_width <= 0 or frame_height <= 0 or maximum_missing_frames < 1:
        raise ValueError("Frame dimensions and maximum_missing_frames must be positive")
    if maximum_speed_pixels_per_frame <= 0:
        raise ValueError("Maximum speed must be positive")
    ordered = sorted((row for row in observations if row.get("label") == "ball"
                      and row.get("track_id") is not None),
                     key=lambda row: int(row["frame_index"]))
    if len({int(row["frame_index"]) for row in ordered}) != len(ordered):
        raise ValueError("At most one observed ball per frame is supported")
    estimates = []
    for left, right in pairwise(ordered):
        if left["track_id"] != right["track_id"]:
            continue
        first, last = int(left["frame_index"]), int(right["frame_index"])
        missing = last - first - 1
        if missing < 1 or missing > maximum_missing_frames:
            continue
        if any(first < cut <= last for cut in (cut_frame_indices or ())):
            continue
        a, b = left["bbox"], right["bbox"]
        ax, ay = (a["x1"]+a["x2"])/2, (a["y1"]+a["y2"])/2
        bx, by = (b["x1"]+b["x2"])/2, (b["y1"]+b["y2"])/2
        if hypot(bx-ax, by-ay)/(missing+1) > maximum_speed_pixels_per_frame:
            continue
        for frame_index in range(first+1, last):
            fraction = (frame_index-first)/(last-first)
            cx, cy = ax+(bx-ax)*fraction, ay+(by-ay)*fraction
            if not (0 <= cx < frame_width and 0 <= cy < frame_height):
                continue
            width = (a["x2"]-a["x1"])*(1-fraction) + (b["x2"]-b["x1"])*fraction
            height = (a["y2"]-a["y1"])*(1-fraction) + (b["y2"]-b["y1"])*fraction
            estimates.append({
                "frame_index": frame_index,
                "timestamp_seconds": left["timestamp_seconds"]*(1-fraction)
                + right["timestamp_seconds"]*fraction,
                "label": "ball_estimate", "observed": False,
                "method": "bounded_linear_interpolation",
                "track_id": left["track_id"],
                "anchor_frame_indices": [first, last],
                "bbox": {"x1": cx-width/2, "y1": cy-height/2,
                         "x2": cx+width/2, "y2": cy+height/2},
            })
    return estimates
