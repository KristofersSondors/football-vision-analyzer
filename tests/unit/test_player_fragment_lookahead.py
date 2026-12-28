from dataclasses import replace

from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead
from tests.unit.test_player_lookahead import crossing


def solve(rows, seconds):
    return resolve_fragment_lookahead(
        rows,
        frames=list(range(max(d.frame_index for d in rows) + 1)),
        frame_rate=25,
        config=LookaheadConfig(seconds=seconds, maximum_missing_seconds=0.8),
    )


def test_fragment_beam_can_reconnect_returning_detections_with_new_source_ids():
    rows = [replace(d, track_id=d.track_id + 2) if d.frame_index >= 21 else d for d in crossing()]
    for seconds in [1, 2]:
        result, audit = solve(rows, seconds)
        assert any(e["accepted"] for e in audit["events"])
        assert all(d.track_id == int(d.detection_id.split("-")[-1]) for d in result)
        assert all(replace(b, track_id=a.track_id) == a for a, b in zip(rows, result, strict=True))


def test_fragment_fixed_lag_has_no_access_to_later_uncommitted_prefix():
    rows = [replace(d, track_id=d.track_id + 2) if d.frame_index >= 21 else d for d in crossing()]
    short = [d for d in rows if d.frame_index < 65]
    a, audit = solve(short, 1)
    b, _ = solve(rows, 1)
    assert [d for d in a if d.frame_index <= audit["finalized_through_frame"]] == [
        d for d in b if d.frame_index <= audit["finalized_through_frame"]
    ]


def test_fragment_zero_delay_is_exact_and_stable_paths_are_not_rewritten():
    rows = crossing(swap=False)
    assert solve(rows, 0)[0] == rows
    assert solve(rows, 1)[0] == rows
