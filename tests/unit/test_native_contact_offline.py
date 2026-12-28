from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.native_contact_offline import (
    confirm_bidirectional_native_candidates,
    merge_directional_candidates,
)


def setup():
    anchors = [Detection(f"a{f}", f, f / 25, "ball", .85, BoundingBox(20 + f, 20, 30 + f, 30),
        track_id=10, role="ball") for f in (0, 1, 12, 13)]
    rows = [{"frame_index": f, "timestamp_seconds": f / 25, "bbox": [20. + f, 20., 10., 10.],
        "score": .8, "on_field": True, "foot_zone": True, "directions": [direction]}
        for f, direction in ((3, "forward"), (4, "forward"), (9, "reverse"), (10, "reverse"))]
    return anchors, rows


def test_native_boxes_scores_existing_identity_and_baseline_preserved():
    anchors, rows = setup()
    original = [d.to_dict() for d in anchors]
    added, evidence = confirm_bidirectional_native_candidates(anchors, rows)
    assert [d.frame_index for d in added] == [3, 4, 9, 10]
    assert all(d.confidence == .8 and d.track_id == 10 for d in added)
    assert all(not e["position_interpolated"] and not e["confidence_changed"] for e in evidence)
    assert [d.to_dict() for d in anchors] == original


@pytest.mark.parametrize("bad", ["only_forward", "off_field", "foot_low", "cut", "different_track", "no_future", "bad_path", "large_boot", "no_adjacent", "spare", "nonball_anchors"])
def test_fail_closed(bad):
    anchors, rows = setup()
    cuts = []
    if bad == "only_forward":
        rows = [dict(p, directions=["forward"]) for p in rows]
    elif bad == "off_field":
        rows = [dict(p, on_field=False) for p in rows]
    elif bad == "foot_low":
        rows = [dict(p, score=.739) for p in rows]
    elif bad == "cut":
        cuts = [6]
    elif bad == "different_track":
        anchors = [replace(d, track_id=11) if d.frame_index > 6 else d for d in anchors]
    elif bad == "no_future":
        anchors = anchors[:2]
    elif bad == "bad_path":
        rows = [dict(p, bbox=[200., 200., 10., 10.]) for p in rows]
    elif bad == "large_boot":
        rows = [dict(p, bbox=[p["bbox"][0], 20., 35., 35.]) for p in rows]
    elif bad == "no_adjacent":
        rows = [rows[0], rows[2]]
    elif bad == "spare":
        rows = [dict(p, role="spare_ball") for p in rows]
    elif bad == "nonball_anchors":
        anchors = [replace(d, label="player") for d in anchors]
    assert confirm_bidirectional_native_candidates(anchors, rows, cut_frames=cuts)[0] == []


def test_merge_keeps_actual_box_not_an_average_and_abstains_on_competition():
    _, rows = setup()
    a = rows[0]
    b = dict(a, score=.9, bbox=[23.5, 20., 10., 10.], directions=["reverse"])
    merged = merge_directional_candidates([a, b])
    assert merged[0]["bbox"] == b["bbox"] and merged[0]["directions"] == ["forward", "reverse"]
    assert merge_directional_candidates([a, dict(b, bbox=[100., 20., 10., 10.])]) == []


def test_invalid_observation_rejected():
    anchors, rows = setup()
    with pytest.raises(ValueError):
        confirm_bidirectional_native_candidates(anchors, [dict(rows[0], score=float("nan"))])


def test_invalid_path_neighbor_cannot_confirm_otherwise_isolated_candidate():
    anchors, rows = setup()
    rows = [rows[0], dict(rows[1], bbox=[200., 200., 10., 10.]), rows[2], dict(rows[3], on_field=False)]
    assert confirm_bidirectional_native_candidates(anchors, rows)[0] == []


def test_isolated_reverse_candidate_cannot_unlock_an_extended_forward_gap():
    anchors, rows = setup()
    # Forward observations form a pair, but the reverse observation is isolated
    # from both an actual adjacent anchor and another valid native observation.
    # It must not be used as accepted evidence to unlock the longer gap.
    assert confirm_bidirectional_native_candidates(anchors, rows[:3])[0] == []
