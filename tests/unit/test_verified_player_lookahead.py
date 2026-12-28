from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_verified import (
    ViewVerificationConfig,
    clean_view_flags,
    resolve_verified_lookahead,
    verify_changed_segments,
)
from tests.unit.test_player_lookahead import crossing


def example(count=400, **kwargs):
    return [
        replace(d, track_id=d.track_id + 2) if d.frame_index >= 21 else d
        for d in crossing(count=count, **kwargs)
    ]


def features_for(source, *, identical=False, wrong_after=None):
    grouped = {}
    for d in source:
        grouped.setdefault(d.frame_index, []).append(d)
    result = {}
    for batch in grouped.values():
        for d, clean in zip(batch, clean_view_flags(batch), strict=True):
            if clean:
                subject = int(d.detection_id.split("-")[-1])
                if wrong_after is not None and d.frame_index >= wrong_after:
                    subject = 1 - subject
                result[d.detection_id] = np.ones(2) if identical else np.eye(2)[subject]
    return result


def resolve(source, features, count=400):
    return resolve_verified_lookahead(
        source,
        frames=list(range(count)),
        frame_rate=25,
        config=LookaheadConfig(seconds=10, maximum_missing_seconds=0.8),
        clean_features=features,
    )


def test_clean_distinct_views_confirm_motion_without_changing_measurements():
    source = example()
    result, audit = resolve(source, features_for(source))
    assert any(e["accepted"] for e in audit["events"])
    assert all(d.track_id == int(d.detection_id.split("-")[-1]) for d in result)
    assert all(replace(b, track_id=a.track_id) == a for a, b in zip(source, result, strict=True))
    for event in audit["events"]:
        for attempt in event["attempts"]:
            if attempt["accepted"]:
                view = attempt["view_verification"]
                assert view["accepted"]
                for segment in view["segments"]:
                    assert all(
                        f < event["start_frame"] for bank in segment["gallery_frames"] for f in bank
                    )
    assert audit["maximum_future_evidence_seconds"] <= 10


@pytest.mark.parametrize("kind", ["missing", "same-kit", "contradicting"])
def test_appearance_uncertainty_does_not_confirm_a_correction(kind):
    source = example()
    features = (
        {}
        if kind == "missing"
        else features_for(
            source,
            identical=kind == "same-kit",
            wrong_after=21 if kind == "contradicting" else None,
        )
    )
    result, audit = resolve(source, features)
    assert result == source
    assert not any(e["accepted"] for e in audit["events"])
    assert any("view_verification" in a for e in audit["events"] for a in e["attempts"])


def test_transient_interior_swap_needs_evidence_even_when_endpoints_match():
    source = crossing(count=5, swap=False)
    window = [[d for d in source if d.frame_index == f] for f in range(5)]
    node = SimpleNamespace(trace=((0, 1), (0, 1), (1, 0), (0, 1), (0, 1)))
    galleries = {i: [(-3, np.eye(2)[i]), (-2, np.eye(2)[i]), (-1, np.eye(2)[i])] for i in [0, 1]}
    view = verify_changed_segments(
        node, window, (0, 1), {}, galleries, features_for(source), ViewVerificationConfig()
    )
    assert not view["accepted"]
    assert view["reason"] == "insufficient_clean_changed_segment"


def test_clean_gate_and_descriptor_validation_fail_closed():
    source = example()
    features = features_for(source)
    overlap = next(d.detection_id for d in source if d.detection_id not in features)
    with pytest.raises(ValueError, match="non-clean"):
        resolve(source, {**features, overlap: [1.0, 0.0]})
    for vector in [[0.0, 0.0], [float("nan"), 0.0], [1.0, 0.0, 0.0]]:
        with pytest.raises(ValueError, match="descriptor"):
            resolve(source, {**features, next(iter(features)): vector})
    with pytest.raises(ValueError, match="not present"):
        resolve(source, {"not-a-source-detection": [1.0, 0.0]})


def test_verified_prefix_is_stable_after_more_video_is_added():
    source = example()
    complete, _ = resolve(source, features_for(source))
    short = [d for d in source if d.frame_index < 325]
    result, audit = resolve(short, features_for(short), count=325)
    assert [d for d in result if d.frame_index <= audit["finalized_through_frame"]] == [
        d for d in complete if d.frame_index <= audit["finalized_through_frame"]
    ]


@pytest.mark.parametrize(
    "settings",
    [
        {"minimum_margin": -1},
        {"minimum_support": 9},
        {"spacing_frames": 0},
        {"history_seconds": float("inf")},
    ],
)
def test_invalid_verification_settings_fail(settings):
    with pytest.raises(ValueError):
        ViewVerificationConfig(**settings)
