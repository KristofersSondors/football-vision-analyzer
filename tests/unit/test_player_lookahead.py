from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.lookahead import LookaheadConfig, resolve_player_lookahead


def crossing(count=100, *, swap=True, teams=False, third=False):
    rows = []
    for frame in range(count):
        for subject, x in enumerate([40 + 3 * frame, 160 - 3 * frame]):
            identity = 1 - subject if swap and frame >= 21 else subject
            rows.append(
                Detection(
                    f"{frame}-{subject}",
                    frame,
                    frame / 25,
                    "player",
                    0.81234567,
                    BoundingBox(x, 80 + subject * 8, x + 20, 120 + subject * 8),
                    track_id=identity,
                    team_label=(f"team{subject}" if teams else "unknown"),
                )
            )
        if third:
            rows.append(
                Detection(
                    f"{frame}-third",
                    frame,
                    frame / 25,
                    "player",
                    0.9,
                    BoundingBox(100, 85, 120, 125),
                    track_id=2,
                )
            )
    return rows


def resolve(rows, seconds, **kwargs):
    return resolve_player_lookahead(
        rows,
        frames=list(range(max(d.frame_index for d in rows) + 1)),
        frame_rate=25,
        config=LookaheadConfig(seconds=seconds),
        **kwargs,
    )


def test_zero_lookahead_is_exact_and_positive_lag_repairs_a_synthetic_persistent_swap():
    rows = crossing()
    assert resolve(rows, 0)[0] == rows
    for seconds in [1, 2]:
        result, audit = resolve(rows, seconds)
        assert any(e["accepted"] for e in audit["events"])
        for d in result:
            assert d.track_id == int(d.detection_id.split("-")[-1])
        assert audit["maximum_future_evidence_seconds"] <= seconds
        assert all(replace(b, track_id=a.track_id) == a for a, b in zip(rows, result, strict=True))


def test_stable_crossing_is_not_rewritten_and_opponents_or_third_people_abstain():
    stable = crossing(swap=False)
    assert resolve(stable, 1)[0] == stable
    for rows in [crossing(teams=True), crossing(third=True)]:
        result, audit = resolve(rows, 1)
        assert result == rows
        assert not any(e["accepted"] for e in audit["events"])


def test_committed_prefix_is_invariant_to_later_observations():
    full = crossing()
    short = [d for d in full if d.frame_index < 60]
    a, audit = resolve(short, 1)
    b, _ = resolve(full, 1)
    committed = audit["finalized_through_frame"]
    assert [d for d in a if d.frame_index <= committed] == [
        d for d in b if d.frame_index <= committed
    ]
    incomplete = crossing(count=35)
    result, audit = resolve(incomplete, 1)
    assert result == incomplete
    assert any(e.get("reason") == "incomplete_future_horizon" for e in audit["events"])


def test_ball_and_untracked_rows_are_unchanged_and_invalid_sources_fail():
    rows = crossing()
    ball = Detection("ball", 20, 0.8, "ball", 0.7, BoundingBox(90, 130, 95, 135), track_id=90)
    unknown = Detection("unknown", 20, 0.8, "player", 0.4, BoundingBox(10, 100, 20, 140))
    result, _ = resolve(rows + [ball, unknown], 1)
    assert result[-2:] == [ball, unknown]
    with pytest.raises(ValueError, match="cut"):
        resolve(rows, 1, scene_cut_frames=(50,))
    with pytest.raises(ValueError, match="unique"):
        resolve(rows + [rows[0]], 1)
    with pytest.raises(ValueError, match="rejected"):
        resolve(
            [
                replace(d, field_filter_accepted=False) if d.detection_id == "0-0" else d
                for d in rows
            ],
            1,
        )
