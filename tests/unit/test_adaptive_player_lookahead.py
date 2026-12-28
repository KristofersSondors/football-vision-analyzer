from dataclasses import replace

import pytest

from football_vision.tracking import lookahead_adaptive
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_adaptive import resolve_adaptive_lookahead
from tests.unit.test_player_lookahead import crossing


def test_adaptive_accepts_earliest_supported_window_and_preserves_observations():
    source = [
        replace(d, track_id=d.track_id + 2) if d.frame_index >= 21 else d
        for d in crossing(count=400)
    ]
    result, audit = resolve_adaptive_lookahead(
        source,
        frames=list(range(400)),
        frame_rate=25,
        config=LookaheadConfig(seconds=10, maximum_missing_seconds=0.8),
    )
    accepted = [e for e in audit["events"] if e["accepted"]]
    assert accepted and accepted[0]["chosen_seconds"] == 1
    assert len(accepted[0]["attempts"]) == 1
    assert all(d.track_id == int(d.detection_id.split("-")[-1]) for d in result)
    assert all(replace(b, track_id=a.track_id) == a for a, b in zip(source, result, strict=True))


def test_adaptive_rejects_invalid_schedule_and_does_not_rewrite_stable_tracks():
    source = crossing(swap=False)
    result, _ = resolve_adaptive_lookahead(
        source,
        frames=list(range(100)),
        frame_rate=25,
        config=LookaheadConfig(seconds=10, maximum_missing_seconds=0.8),
    )
    assert result == source
    with pytest.raises(ValueError, match="horizons"):
        resolve_adaptive_lookahead(
            source,
            frames=list(range(100)),
            frame_rate=25,
            config=LookaheadConfig(seconds=2),
            horizons=(2, 1),
        )


def test_adaptive_scheduler_waits_after_uncertainty_and_stops_at_first_clear_path(monkeypatch):
    original = lookahead_adaptive._solve

    def initially_uncertain(window, *args):
        # Isolate scheduling, not an assertion about football recognition accuracy.
        if len(window) == 26:
            return None, {"accepted": False, "reason": "unit_test_ambiguous_short_window"}
        return original(window, *args)

    monkeypatch.setattr(lookahead_adaptive, "_solve", initially_uncertain)
    source = [
        replace(d, track_id=d.track_id + 2) if d.frame_index >= 21 else d
        for d in crossing(count=400)
    ]
    _, audit = resolve_adaptive_lookahead(
        source,
        frames=list(range(400)),
        frame_rate=25,
        config=LookaheadConfig(seconds=10, maximum_missing_seconds=0.8),
    )
    accepted = [e for e in audit["events"] if e["accepted"]]
    assert accepted and accepted[0]["chosen_seconds"] == 2
    assert [a["seconds"] for a in accepted[0]["attempts"]] == [1, 2]
    assert audit["maximum_future_evidence_seconds"] == 2


def test_unresolved_adaptive_attempts_do_not_skip_the_entire_maximum_wait(monkeypatch):
    monkeypatch.setattr(
        lookahead_adaptive,
        "_solve",
        lambda *args: (None, {"accepted": False, "reason": "unit_test_unresolved"}),
    )
    # Keep two measured people close throughout; no correction is supported.
    source = [
        replace(d, bbox=replace(d.bbox, x1=100, x2=120), track_id=int(d.detection_id[-1]))
        for d in crossing(count=400, swap=False)
    ]
    result, audit = resolve_adaptive_lookahead(
        source,
        frames=list(range(400)),
        frame_rate=25,
        config=LookaheadConfig(seconds=10, maximum_missing_seconds=0.8),
    )
    assert result == source
    first, second = audit["events"][:2]
    assert [a["seconds"] for a in first["attempts"]] == [1, 2, 3, 5, 10]
    assert second["start_frame"] - first["start_frame"] == 26
    assert audit["maximum_future_evidence_seconds"] == 10
