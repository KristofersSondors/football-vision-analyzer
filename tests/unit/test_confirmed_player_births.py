from dataclasses import replace

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.confirmed_player_births import confirm_player_births


def fixture():
    forward = [
        Detection(
            f"x-{f}",
            f,
            f / 25,
            "player",
            0.8,
            BoundingBox(f, 0, f + 20, 60),
            track_id=None if f == 0 else 7,
        )
        for f in range(4)
    ]
    backward = [replace(r, track_id=42, raw_track_id=r.track_id) for r in forward]
    return forward, backward


def test_confirmed_birth_restores_existing_measurement_without_modifying_fields():
    forward, backward = fixture()
    output, audit = confirm_player_births(forward, backward)
    assert audit["restored_actual_observations"] == 1
    assert output[0].track_id == 7
    assert output[1:] == forward[1:]
    assert replace(output[0], track_id=None) == forward[0]


def test_unconfirmed_future_different_reverse_identity_and_low_scores_abstain():
    for mode in ["short", "different-reverse", "low-score", "large-jump"]:
        forward, backward = fixture()
        if mode == "short":
            forward, backward = forward[:3], backward[:3]
        if mode == "different-reverse":
            backward[0] = replace(backward[0], track_id=99)
        if mode == "low-score":
            forward[0] = replace(forward[0], confidence=0.4)
            backward[0] = replace(backward[0], confidence=0.4)
        if mode == "large-jump":
            forward[0] = replace(forward[0], bbox=BoundingBox(300, 0, 320, 60))
            backward[0] = replace(backward[0], bbox=forward[0].bbox)
        output, audit = confirm_player_births(forward, backward)
        assert output == forward
        assert audit["restored_actual_observations"] == 0


def test_occupied_identity_or_absent_source_is_never_duplicated():
    forward, backward = fixture()
    other = replace(
        forward[0], detection_id="occupied", bbox=BoundingBox(100, 0, 120, 60), track_id=7
    )
    forward.insert(0, other)
    backward.insert(0, replace(other, track_id=77, raw_track_id=7))
    output, audit = confirm_player_births(forward, backward)
    assert output == forward
    assert audit["restored_actual_observations"] == 0
