from dataclasses import replace

from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead
from tests.unit.test_player_lookahead import crossing


def test_future_pair_with_an_opposing_known_team_cannot_take_incoming_identities():
    rows = [
        replace(d, track_id=d.track_id + 2, team_label="opponents")
        if d.frame_index >= 21
        else replace(d, team_label="home")
        for d in crossing()
    ]
    result, audit = resolve_fragment_lookahead(
        rows,
        frames=list(range(100)),
        frame_rate=25,
        config=LookaheadConfig(seconds=1, maximum_missing_seconds=0.8),
    )
    assert result == rows
    assert not any(e["accepted"] for e in audit["events"])
