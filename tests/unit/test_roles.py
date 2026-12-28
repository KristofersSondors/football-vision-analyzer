from dataclasses import replace

from football_vision.classification import GoalkeeperRoleAssigner
from football_vision.common.config import RoleClassificationConfig
from football_vision.common.schemas import BoundingBox, Detection


def test_assigns_one_unknown_track_dwelling_in_goal_zone_as_goalkeeper() -> None:
    config = RoleClassificationConfig(
        enabled=True,
        goal_zones=[[[0.75, 0.25], [1.0, 0.25], [1.0, 0.8], [0.75, 0.8]]],
        minimum_observations=3,
        minimum_goal_zone_fraction=0.7,
    )
    assigner = GoalkeeperRoleAssigner(config)
    for frame in range(3):
        assigner.observe(
            Detection(
                detection_id=f"d-{frame}",
                frame_index=frame,
                timestamp_seconds=frame / 10,
                label="player",
                confidence=0.9,
                bbox=BoundingBox(80, 30, 90, 60),
                track_id=4,
            ),
            width=100,
            height=100,
        )

    roles = assigner.assign({4: ("unknown", 0.0, False)})

    assert roles[4][0] == "goalkeeper"
    assert roles[4][1] == 1.0


def test_can_assign_goalkeeper_even_when_kit_classifier_gave_a_team() -> None:
    config = RoleClassificationConfig(
        enabled=True,
        goal_zones=[[[0.0, 0.2], [0.3, 0.2], [0.3, 0.8], [0.0, 0.8]]],
        minimum_observations=2,
        minimum_goal_zone_fraction=0.7,
        require_unknown_team=False,
    )
    assigner = GoalkeeperRoleAssigner(config)
    for frame in range(2):
        assigner.observe(
            Detection(
                detection_id=f"gk-{frame}",
                frame_index=frame,
                timestamp_seconds=frame / 10,
                label="player",
                confidence=0.9,
                bbox=BoundingBox(10, 30, 20, 60),
                track_id=8,
            ),
            width=100,
            height=100,
        )

    roles = assigner.assign({8: ("Tottenham", 0.9, False)})

    assert roles[8] == ("goalkeeper", 1.0)


def test_equal_goal_zone_candidates_abstain_instead_of_using_track_id() -> None:
    assigner = GoalkeeperRoleAssigner(
        RoleClassificationConfig(
            enabled=True,
            goal_zones=[[[0, 0], [1, 0], [1, 1], [0, 1]]],
            minimum_observations=2,
        )
    )
    for frame in range(2):
        for track_id in (4, 8):
            assigner.observe(
                Detection(
                    detection_id=f"person-{track_id}-{frame}",
                    frame_index=frame,
                    timestamp_seconds=frame / 10,
                    label="player",
                    confidence=0.9,
                    bbox=BoundingBox(20, 20, 30, 60),
                    track_id=track_id,
                ),
                width=100,
                height=100,
            )

    assert assigner.assign({}) == {}


def test_rejected_staff_is_not_evidence_for_a_goalkeeper_role() -> None:
    assigner = GoalkeeperRoleAssigner(
        RoleClassificationConfig(
            enabled=True,
            goal_zones=[[[0, 0], [1, 0], [1, 1], [0, 1]]],
            minimum_observations=2,
        )
    )
    person = Detection(
        detection_id="staff",
        frame_index=0,
        timestamp_seconds=0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(20, 20, 30, 60),
        track_id=8,
        field_filter_accepted=False,
        participant_status="uncertain",
    )
    for frame in range(2):
        assigner.observe(replace(person, frame_index=frame), width=100, height=100)

    assert assigner.assign({}) == {}


def test_nonoverlapping_goalkeeper_tracklets_do_not_compete_for_the_role() -> None:
    assigner = GoalkeeperRoleAssigner(
        RoleClassificationConfig(
            enabled=True,
            goal_zones=[[[0, 0], [1, 0], [1, 1], [0, 1]]],
            minimum_observations=2,
        )
    )
    for frame, track_id in ((0, 17), (1, 17), (3, 35), (4, 35)):
        assigner.observe(
            Detection(
                detection_id=f"keeper-{frame}",
                frame_index=frame,
                timestamp_seconds=frame / 10,
                label="player",
                confidence=0.9,
                bbox=BoundingBox(20, 20, 30, 60),
                track_id=track_id,
            ),
            width=100,
            height=100,
        )

    assert assigner.assign({}) == {
        17: ("goalkeeper", 1.0),
        35: ("goalkeeper", 1.0),
    }
