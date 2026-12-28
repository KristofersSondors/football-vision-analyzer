"""Conservative measured-only additions from a separate player-specific model."""

from dataclasses import replace
from math import isfinite

from football_vision.detection.postprocess import _intersection_over_union


def merge_player_detectors(baseline, candidates, *, minimum_confidence):
    if not isfinite(minimum_confidence) or not 0 < minimum_confidence < 1:
        raise ValueError("Require a finite detector confidence cutoff within (0,1)")
    combined = [*baseline, *candidates]
    if (
        len({d.frame_index for d in combined}) > 1
        or len({d.timestamp_seconds for d in combined}) > 1
    ):
        raise ValueError("Detector observations must share the current source frame/time")
    if any(d.track_id is not None for d in combined):
        raise ValueError("Merge measured detections before identity association")
    for group in [baseline, candidates]:
        if len({d.detection_id for d in group}) != len(group):
            raise ValueError("Repeated source detector observation")
    result = list(baseline)
    for candidate in sorted(candidates, key=lambda d: (-d.confidence, d.detection_id)):
        if (
            candidate.label != "player"
            or candidate.confidence < minimum_confidence
            or not candidate.field_filter_accepted
            or candidate.participant_status == "off_field"
            or candidate.role in {"referee", "staff"}
            or candidate.team_conflict
            or candidate.bbox.height < 18
            or candidate.bbox.width < 6
        ):
            continue
        duplicate = False
        for current in result:
            if current.label != "player":
                continue
            a, b = candidate.bbox, current.bbox
            intersection = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(
                0.0, min(a.y2, b.y2) - max(a.y1, b.y1)
            )
            if (
                _intersection_over_union(a, b) > 0.20
                or intersection / min(a.width * a.height, b.width * b.height) > 0.60
            ):
                duplicate = True
                break
        if not duplicate:
            identifier = "trained-player-" + candidate.detection_id
            if any(d.detection_id == identifier for d in result):
                raise ValueError("Detector provenance identifiers collided")
            result.append(replace(candidate, detection_id=identifier))
    return result
