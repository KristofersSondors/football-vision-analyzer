"""Refine existing person boxes with agreeing native views, without extra births."""

import numpy as np

from football_vision.detection.postprocess import _intersection_over_union
from football_vision.tracking.association import thresholded_assignment


def refine_player_boxes(baseline, details):
    """Select an actual higher-confidence two-view box for an unambiguous anchor.

    No additional person is introduced, confidence/geometry is not averaged and
    unresolved overlaps abstain. This does not classify referees or infer hidden
    people. Inputs must already pass the same field filter as the baseline.
    """
    from football_vision.detection.player_detail_agreement import _view

    rows = baseline + details
    if len({d.frame_index for d in rows}) > 1 or len({d.timestamp_seconds for d in rows}) > 1:
        raise ValueError("Require one source frame/time")
    if len({d.detection_id for d in rows}) != len(rows):
        raise ValueError("Repeated source observation")
    candidates = []
    for d in sorted(details, key=lambda r: (-r.confidence, r.detection_id)):
        if (
            d.label != "player"
            or d.confidence < 0.65
            or not d.field_filter_accepted
            or d.participant_status == "off_field"
        ):
            continue
        support = {
            _view(other)
            for other in details
            if other.label == "player"
            and other.confidence >= 0.65
            and other.field_filter_accepted
            and other.participant_status != "off_field"
            and _intersection_over_union(d.bbox, other.bbox) >= 0.6
        }
        if len(support) >= 2 and not any(
            _intersection_over_union(d.bbox, other.bbox) > 0.4 for other in candidates
        ):
            candidates.append(d)
    similarities = np.zeros((len(baseline), len(candidates)))
    for i, anchor in enumerate(baseline):
        for j, candidate in enumerate(candidates):
            a, b = anchor.bbox, candidate.bbox
            if candidate.confidence < anchor.confidence + 0.05:
                continue
            foot_distance = np.hypot((a.x1 + a.x2 - b.x1 - b.x2) / 2, a.y2 - b.y2)
            if (
                not 0.5 <= b.height / a.height <= 2
                or not 0.5 <= b.width / a.width <= 2
                or foot_distance > 0.35 * a.height
            ):
                continue
            similarities[i, j] = _intersection_over_union(a, b)
    # Ambiguity veto: one native observation must not plausibly replace two anchors.
    for j in range(len(candidates)):
        scores = np.sort(similarities[:, j])[::-1]
        if len(scores) > 1 and scores[1] >= 0.3 and scores[0] - scores[1] < 0.15:
            similarities[:, j] = 0
    matches, _, _ = thresholded_assignment(similarities, 0.5)
    replacements = dict(matches)
    return [
        candidates[replacements[i]] if i in replacements else anchor
        for i, anchor in enumerate(baseline)
    ]
