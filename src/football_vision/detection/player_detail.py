"""Optional native-pixel player-group crops; no truth, forecasts or score changes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection


def player_detail_windows(
    detections: list[Detection], *, width: int, height: int, maximum_windows: int = 4
) -> list[tuple[int, int, int, int]]:
    """Greedily cover small, accepted people with fixed native 512x384 windows.

    Only actual current observations select windows. A missing person with no
    detected neighbour cannot trigger a search. This is not a pose estimator.
    """
    if width < 1 or height < 1 or type(maximum_windows) is not int or maximum_windows < 1:
        raise ValueError("Require positive image dimensions and integer window budget")
    if len({d.frame_index for d in detections}) > 1:
        raise ValueError("Plan windows for one frame only")
    anchors = sorted(
        [
            d
            for d in detections
            if d.label == "player"
            and d.confidence >= 0.35
            and d.field_filter_accepted
            and d.participant_status != "off_field"
            and d.bbox.height <= 80
        ],
        key=lambda d: d.detection_id,
    )
    crop_width, crop_height = min(width, 512), min(height, 384)
    centers = [((d.bbox.x1 + d.bbox.x2) / 2, (d.bbox.y1 + d.bbox.y2) / 2) for d in anchors]
    candidates = set()
    for x, y in centers:
        left = min(max(round(x - crop_width / 2), 0), width - crop_width)
        top = min(max(round(y - crop_height / 2), 0), height - crop_height)
        candidates.add((left, top, left + crop_width, top + crop_height))
    uncovered, selected = set(range(len(anchors))), []
    for _ in range(maximum_windows):
        choices = []
        for bounds in sorted(candidates):
            x1, y1, x2, y2 = bounds
            covered = {
                i
                for i in uncovered
                if x1 + 16 <= centers[i][0] <= x2 - 16 and y1 + 16 <= centers[i][1] <= y2 - 16
            }
            score = sum(2 if anchors[i].bbox.height < 40 else 1 for i in covered)
            if covered:
                choices.append((score, bounds, covered))
        if not choices:
            break
        # Explicit tie break, independent of caller order or set iteration order.
        _, bounds, covered = min(choices, key=lambda item: (-item[0], item[1]))
        selected.append(bounds)
        uncovered -= covered
        candidates.remove(bounds)
    return selected


def detect_player_details(
    detector,
    image: np.ndarray,
    anchors: list[Detection],
    *,
    frame_index: int,
    timestamp_seconds: float,
):
    """Return real detector boxes mapped from actual native crops, plus crop bounds."""
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("Require a nonempty BGR image")
    if any(
        d.frame_index != frame_index or abs(d.timestamp_seconds - timestamp_seconds) > 1e-6
        for d in anchors
    ):
        raise ValueError("Anchors must belong to the current source frame/time")
    height, width = image.shape[:2]
    windows = player_detail_windows(anchors, width=width, height=height)
    observations = []
    for index, (left, top, right, bottom) in enumerate(windows):
        local = detector.detect(
            image[top:bottom, left:right],
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
        )
        for row in local:
            if row.label != "player":
                continue
            if (
                row.frame_index != frame_index
                or row.timestamp_seconds != timestamp_seconds
                or row.track_id is not None
            ):
                raise ValueError(
                    "Crop detector returned a misaligned or already tracked observation"
                )
            box = row.bbox
            # Reject patch-truncated people, except where the source image itself ends.
            if (
                left > 0
                and box.x1 < 8
                or top > 0
                and box.y1 < 8
                or right < width
                and box.x2 > right - left - 8
                or bottom < height
                and box.y2 > bottom - top - 8
            ):
                continue
            if box.x1 < 0 or box.y1 < 0 or box.x2 > right - left or box.y2 > bottom - top:
                raise ValueError("Crop detector returned unseen image coordinates")
            if box.height < 18:
                continue
            observations.append(
                replace(
                    row,
                    detection_id=f"f{frame_index:08d}-native{index:02d}-{row.detection_id}",
                    bbox=BoundingBox(box.x1 + left, box.y1 + top, box.x2 + left, box.y2 + top),
                )
            )
    return observations, windows
