"""Conservative additions only: baseline protection and two actual crop views."""

import re

from football_vision.common.schemas import Detection
from football_vision.detection.postprocess import _intersection_over_union


def _overlap_fraction(first, second):
    intersection = max(0, min(first.x2, second.x2) - max(first.x1, second.x1)) * max(
        0, min(first.y2, second.y2) - max(first.y1, second.y1)
    )
    return intersection / min(first.width * first.height, second.width * second.height)


def _view(detection):
    match = re.search(r"-native(\d{2})-", detection.detection_id)
    if match is None:
        raise ValueError("Native agreement requires explicit crop-view provenance")
    return int(match[1])


def corroborated_player_additions(baseline: list[Detection], details: list[Detection]):
    """Never replace a baseline box or boost confidence using correlated views.

    At least two distinct crop views must overlap >=.6 IoU. A candidate is not
    novel if it overlaps an existing box >.2 IoU or >.6 smaller-box containment.
    The result is the strongest real native observation, not averaged geometry.
    This is not a referee classifier; all resulting people still need role checks.
    """
    rows = baseline + details
    if len({d.frame_index for d in rows}) > 1 or len({d.timestamp_seconds for d in rows}) > 1:
        raise ValueError("Require one source frame/time")
    if len({d.detection_id for d in rows}) != len(rows):
        raise ValueError("Repeated source observation")
    candidates = [
        d
        for d in details
        if d.label == "player"
        and d.confidence >= 0.65
        and d.field_filter_accepted
        and d.participant_status != "off_field"
    ]
    for d in candidates:
        _view(d)
    selected = []
    for d in sorted(candidates, key=lambda r: (-r.confidence, r.detection_id)):
        if any(
            _intersection_over_union(d.bbox, other.bbox) > 0.2
            or _overlap_fraction(d.bbox, other.bbox) > 0.6
            for other in baseline + selected
        ):
            continue
        supporters = {
            _view(other)
            for other in candidates
            if _intersection_over_union(d.bbox, other.bbox) >= 0.6
        }
        if len(supporters) >= 2:
            selected.append(d)
    return list(baseline) + selected
