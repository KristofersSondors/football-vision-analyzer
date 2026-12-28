from __future__ import annotations

import json
from dataclasses import replace

from football_vision.classification import ReciprocalTeamSwapResolver, TeamEvidence
from football_vision.common.config import TeamClassificationConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.pipeline import _finalize_detections


def _config(**overrides: object) -> TeamClassificationConfig:
    values: dict[str, object] = {
        "light_team_label": "Tottenham",
        "green_team_label": "Watford",
        "identity_baseline_observations": 5,
        "identity_reciprocal_window_observations": 5,
        "identity_reciprocal_required_observations": 4,
        "identity_confirmation_observations": 3,
        "identity_contact_window_seconds": 2.0,
    }
    values.update(overrides)
    return TeamClassificationConfig(**values)


def _detection(frame: int, track_id: int, *, x: float) -> Detection:
    return Detection(
        detection_id=f"f{frame}-t{track_id}",
        frame_index=frame,
        timestamp_seconds=frame / 10,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(x, 20, x + 20, 70),
        source_class_id=1,
        track_id=track_id,
    )


def _evidence(label: str, *, margin: float = 0.8) -> TeamEvidence:
    return TeamEvidence(
        label=label,
        best_index=0 if label == "Tottenham" else 1,
        best_score=0.6,
        margin=margin,
        reliable=label != "unknown",
    )


def _observe_pair(
    resolver: ReciprocalTeamSwapResolver,
    frame: int,
    *,
    x_a: float,
    x_b: float,
    label_a: str,
    label_b: str,
) -> None:
    detections = [
        _detection(frame, 10, x=x_a),
        _detection(frame, 21, x=x_b),
    ]
    resolver.observe(
        detections,
        {
            detections[0].detection_id: _evidence(label_a),
            detections[1].detection_id: _evidence(label_b),
        },
    )


def _confirmed_swap_resolver() -> ReciprocalTeamSwapResolver:
    resolver = ReciprocalTeamSwapResolver(_config())
    for frame in range(5):
        _observe_pair(
            resolver,
            frame,
            x_a=10,
            x_b=80,
            label_a="Tottenham",
            label_b="Watford",
        )
    _observe_pair(
        resolver,
        5,
        x_a=40,
        x_b=44,
        label_a="Tottenham",
        label_b="Watford",
    )
    for frame in range(6, 11):
        _observe_pair(
            resolver,
            frame,
            x_a=80,
            x_b=10,
            label_a="Watford",
            label_b="Tottenham",
        )
    return resolver


def test_repairs_a_confirmed_reciprocal_swap_at_the_first_reciprocal_frame() -> None:
    resolver = _confirmed_swap_resolver()

    events = resolver.finalize()

    assert len(events) == 1
    assert events[0].effective_frame_index == 6
    assert events[0].confirmed_frame_index == 8
    assert resolver.resolve(10, 5) == 10
    assert resolver.resolve(21, 5) == 21
    assert resolver.resolve(10, 6) == 21
    assert resolver.resolve(21, 6) == 10
    assert resolver.resolve(999, 100) == 999


def test_repairs_global_team_assignments_with_pre_contact_labels() -> None:
    resolver = _confirmed_swap_resolver()
    base = {
        10: ("Watford", 0.4, True),
        21: ("unknown", 0.0, True),
    }

    repaired = resolver.repair_team_assignments(base)

    assert repaired[10] == ("Tottenham", 1.0, False)
    assert repaired[21] == ("Watford", 1.0, False)
    diagnostics = resolver.diagnostics()
    assert diagnostics["accepted_swaps"] == 1
    assert diagnostics["events"][0]["raw_track_a"] == 10


def test_does_not_swap_without_close_contact() -> None:
    resolver = ReciprocalTeamSwapResolver(_config())
    for frame in range(5):
        _observe_pair(
            resolver,
            frame,
            x_a=10,
            x_b=80,
            label_a="Tottenham",
            label_b="Watford",
        )
    for frame in range(5, 12):
        _observe_pair(
            resolver,
            frame,
            x_a=80,
            x_b=10,
            label_a="Watford",
            label_b="Tottenham",
        )

    assert resolver.finalize() == ()
    assert resolver.resolve(10, 11) == 10


def test_does_not_swap_on_unilateral_overlap_contamination() -> None:
    resolver = ReciprocalTeamSwapResolver(_config())
    for frame in range(5):
        _observe_pair(
            resolver,
            frame,
            x_a=10,
            x_b=80,
            label_a="Tottenham",
            label_b="Watford",
        )
    _observe_pair(
        resolver,
        5,
        x_a=40,
        x_b=44,
        label_a="Tottenham",
        label_b="Tottenham",
    )
    for frame in range(6, 13):
        _observe_pair(
            resolver,
            frame,
            x_a=80,
            x_b=10,
            label_a="Watford",
            label_b="Watford",
        )

    assert resolver.finalize() == ()


def test_does_not_swap_on_short_reciprocal_noise() -> None:
    resolver = ReciprocalTeamSwapResolver(_config())
    for frame in range(5):
        _observe_pair(
            resolver,
            frame,
            x_a=10,
            x_b=80,
            label_a="Tottenham",
            label_b="Watford",
        )
    _observe_pair(
        resolver,
        5,
        x_a=40,
        x_b=44,
        label_a="Tottenham",
        label_b="Watford",
    )
    for frame in range(6, 13):
        reciprocal = frame in {7, 8}
        _observe_pair(
            resolver,
            frame,
            x_a=80,
            x_b=10,
            label_a="Watford" if reciprocal else "Tottenham",
            label_b="Tottenham" if reciprocal else "Watford",
        )

    assert resolver.finalize() == ()


def test_disabled_resolver_is_an_identity_mapping() -> None:
    resolver = ReciprocalTeamSwapResolver(_config(identity_repair_enabled=False))
    _observe_pair(
        resolver,
        0,
        x_a=40,
        x_b=44,
        label_a="Tottenham",
        label_b="Watford",
    )

    assert resolver.finalize() == ()
    assert resolver.resolve(10, 100) == 10


def test_independent_simultaneous_swaps_are_not_blocked_by_cooldown() -> None:
    resolver = ReciprocalTeamSwapResolver(_config())
    for frame in range(11):
        contact = frame == 5
        swapped = frame >= 6
        for first_id, second_id, x_offset in ((10, 21, 0), (30, 41, 200)):
            positions = (40, 44) if contact else ((80, 10) if swapped else (10, 80))
            detections = [
                _detection(frame, first_id, x=positions[0] + x_offset),
                _detection(frame, second_id, x=positions[1] + x_offset),
            ]
            resolver.observe(
                detections,
                {
                    detections[0].detection_id: _evidence("Watford" if swapped else "Tottenham"),
                    detections[1].detection_id: _evidence("Tottenham" if swapped else "Watford"),
                },
            )

    assert len(resolver.finalize()) == 2
    assert resolver.resolve(10, 6) == 21
    assert resolver.resolve(30, 6) == 41


def test_non_contact_tracks_do_not_materialize_full_pair_histories() -> None:
    resolver = ReciprocalTeamSwapResolver(_config())
    for frame in range(4):
        detections = [
            replace(_detection(frame, track_id, x=track_id * 50), timestamp_seconds=frame)
            for track_id in range(24)
        ]
        resolver.observe(detections, {})

    assert resolver.finalize() == ()
    assert resolver.diagnostics()["evaluated_pairs"] == 0


def test_finalization_rewrites_public_id_and_preserves_raw_tracker_id(tmp_path) -> None:
    path = tmp_path / "detections.jsonl"
    records = [
        _detection(5, 10, x=10).to_dict(),
        _detection(6, 10, x=80).to_dict(),
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    _finalize_detections(
        path,
        {
            10: ("Tottenham", 1.0, False),
            21: ("Watford", 1.0, False),
        },
        {},
        ball_label="ball",
        track_id_resolver=lambda track_id, frame: (
            21 if track_id == 10 and frame >= 6 else track_id
        ),
    )

    finalized = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["track_id"] for record in finalized] == [10, 21]
    assert [record["raw_track_id"] for record in finalized] == [10, 10]
    assert [record["team_label"] for record in finalized] == ["Tottenham", "Watford"]
    assert Detection.from_dict(finalized[1]).raw_track_id == 10
