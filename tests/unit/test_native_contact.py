from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.native_contact import (
    confirm_native_track_candidates,
    filter_native_view,
)


def p(score=.8, box=None, **kwargs):
    return {"score": score, "bbox": box or [20., 20., 10., 10.], **kwargs}


def test_two_classifiers_and_checkpoint_agreement_and_size_are_required():
    row = p()
    good = filter_native_view([row], [p()], last_box=row["bbox"], old_scores=[.9], partial_scores=[.8])
    assert good[0]["bbox"] == row["bbox"] and good[0]["score"] == row["score"]
    for witness, old, partial in (([], .9, .9), ([p()], .49, .9), ([p()], .9, .49)):
        assert not filter_native_view([row], witness, last_box=row["bbox"], old_scores=[old], partial_scores=[partial])
    big = p(box=[20., 20., 30., 30.])
    assert not filter_native_view([big], [big], last_box=row["bbox"], old_scores=[1.], partial_scores=[1.])


def setup():
    baseline = [Detection(f"b{f}", f, f / 25, "ball", .85, BoundingBox(20 + f, 20, 30 + f, 30),
                          track_id=10, role="ball") for f in (0, 1, 3, 4)]
    candidate = p(box=[22., 20., 10., 10.], frame_index=2, timestamp_seconds=.08, foot_zone=True, on_field=True)
    return baseline, candidate


def test_actual_position_and_existing_identity_preserved():
    baseline, row = setup()
    added, _ = confirm_native_track_candidates(baseline, [row])
    assert len(added) == 1 and added[0].track_id == 10 and added[0].confidence == .8
    assert added[0].bbox == BoundingBox(22, 20, 32, 30)


@pytest.mark.parametrize("bad", ["foot_confidence", "off_field", "cut", "different_id", "far", "ambiguous", "no_future", "no_adjacent"])
def test_safety_abstention(bad):
    baseline, row = setup()
    candidates, cuts = [row], set()
    if bad == "foot_confidence":
        candidates = [dict(row, score=.73)]
    elif bad == "off_field":
        candidates = [dict(row, on_field=False)]
    elif bad == "cut":
        cuts = {2}
    elif bad == "different_id":
        baseline = [replace(d, track_id=11) if d.frame_index > 2 else d for d in baseline]
    elif bad == "far":
        candidates = [dict(row, bbox=[80., 80., 10., 10.])]
    elif bad == "ambiguous":
        candidates *= 2
    elif bad == "no_future":
        baseline = baseline[:2]
    elif bad == "no_adjacent":
        baseline = [baseline[0], baseline[-1]]
    assert confirm_native_track_candidates(baseline, candidates, cut_frames=cuts)[0] == []
