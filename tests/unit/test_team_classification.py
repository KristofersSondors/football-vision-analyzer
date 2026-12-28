import numpy as np

from football_vision.classification import KitColorTeamClassifier
from football_vision.common.config import TeamClassificationConfig
from football_vision.common.schemas import BoundingBox, Detection


def _detection(track_id: int | None) -> Detection:
    return Detection(
        detection_id=f"d-{track_id}",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(10, 10, 50, 90),
        source_class_id=1,
        track_id=track_id,
    )


def test_classifies_green_and_light_torso_colors() -> None:
    classifier = KitColorTeamClassifier(TeamClassificationConfig())
    green_frame = np.full((100, 60, 3), (0, 180, 0), dtype=np.uint8)
    light_frame = np.full((100, 60, 3), (230, 230, 230), dtype=np.uint8)

    green = classifier.classify(green_frame, [_detection(None)])[0]
    light = classifier.classify(light_frame, [_detection(None)])[0]

    assert green.team_label == "team_green"
    assert green.team_confidence == 1.0
    assert light.team_label == "team_light"
    assert light.team_confidence == 1.0


def test_abstains_on_dark_ambiguous_crop() -> None:
    classifier = KitColorTeamClassifier(TeamClassificationConfig())
    dark_frame = np.full((100, 60, 3), (20, 20, 20), dtype=np.uint8)

    result = classifier.classify(dark_frame, [_detection(3)])[0]

    assert result.team_label == "unknown"
    assert result.team_confidence == 0.0


def test_locked_track_label_does_not_flip_on_one_conflicting_frame() -> None:
    config = TeamClassificationConfig(
        lock_after_observations=2,
        lock_confidence=0.2,
        conflict_confidence=0.5,
        temporal_decay=0.7,
    )
    classifier = KitColorTeamClassifier(config)
    green_frame = np.full((100, 60, 3), (0, 180, 0), dtype=np.uint8)
    white_frame = np.full((100, 60, 3), (230, 230, 230), dtype=np.uint8)

    assert classifier.classify(green_frame, [_detection(7)])[0].team_label == "unknown"
    locked = classifier.classify(green_frame, [_detection(7)])[0]
    conflict = classifier.classify(white_frame, [_detection(7)])[0]

    assert locked.team_label == "team_green"
    assert conflict.team_label == "unknown"
    assert conflict.team_conflict

    final = classifier.final_track_assignments()[7]
    assert final[0] == "team_green"


def test_final_backfill_abstains_when_later_evidence_contradicts_the_lock() -> None:
    config = TeamClassificationConfig(
        lock_after_observations=2,
        lock_confidence=0.2,
        conflict_confidence=0.5,
        temporal_decay=0.7,
    )
    classifier = KitColorTeamClassifier(config)
    green_frame = np.full((100, 60, 3), (0, 180, 0), dtype=np.uint8)
    white_frame = np.full((100, 60, 3), (230, 230, 230), dtype=np.uint8)

    classifier.classify(green_frame, [_detection(7)])
    classifier.classify(green_frame, [_detection(7)])
    for _ in range(12):
        classifier.classify(white_frame, [_detection(7)])

    final = classifier.final_track_assignments()[7]
    assert final[0] == "unknown"
    assert final[1] == 0.0
    assert final[2]


def test_uninformative_crops_do_not_count_toward_a_team_lock() -> None:
    classifier = KitColorTeamClassifier(TeamClassificationConfig(lock_after_observations=4))
    green_frame = np.full((100, 60, 3), (0, 180, 0), dtype=np.uint8)
    red_frame = np.full((100, 60, 3), (0, 0, 180), dtype=np.uint8)
    classifier.classify(green_frame, [_detection(7)])

    for _ in range(5):
        result = classifier.classify(red_frame, [_detection(7)])[0]
        assert result.team_label == "unknown"
    assert classifier.locked_assignments() == {}


def test_missing_kit_evidence_preserves_an_established_team() -> None:
    classifier = KitColorTeamClassifier(TeamClassificationConfig(lock_after_observations=2))
    green_frame = np.full((100, 60, 3), (0, 180, 0), dtype=np.uint8)
    dark_frame = np.zeros((100, 60, 3), dtype=np.uint8)
    classifier.classify(green_frame, [_detection(7)])
    locked = classifier.classify(green_frame, [_detection(7)])[0]

    result = classifier.classify(dark_frame, [_detection(7)])[0]

    assert result.team_label == locked.team_label == "team_green"
    assert result.team_confidence == locked.team_confidence
    assert not result.team_conflict
