from dataclasses import replace

import pytest

from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead
from tests.unit.test_player_lookahead import crossing


@pytest.mark.parametrize("seconds", [3, 5, 10])
def test_long_horizon_uses_available_future_without_changing_measurements(seconds):
    source = [
        replace(d, track_id=d.track_id + 2) if d.frame_index >= 21 else d
        for d in crossing(count=400)
    ]
    result, audit = resolve_fragment_lookahead(
        source,
        frames=list(range(400)),
        frame_rate=25,
        config=LookaheadConfig(seconds=seconds, maximum_missing_seconds=0.8),
    )
    assert any(e["accepted"] for e in audit["events"])
    assert audit["maximum_future_evidence_seconds"] == seconds
    assert all(d.track_id == int(d.detection_id.split("-")[-1]) for d in result)
    assert all(replace(b, track_id=a.track_id) == a for a, b in zip(source, result, strict=True))


def test_ten_second_excerpt_cannot_establish_a_complete_ten_second_encounter_horizon():
    source = crossing(count=250)
    result, audit = resolve_fragment_lookahead(
        source,
        frames=list(range(250)),
        frame_rate=25,
        config=LookaheadConfig(seconds=10, maximum_missing_seconds=0.8),
    )
    assert result == source
    assert audit["events"]
    assert all(e["reason"] == "incomplete_future_horizon" for e in audit["events"])
    assert audit["maximum_future_evidence_seconds"] == 0
