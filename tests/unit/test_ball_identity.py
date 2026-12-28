from dataclasses import replace

from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.ball import BallTracker


def ball(frame, x=100, confidence=0.9, role="ball"):
    return Detection(f"{frame}-{x}", frame, frame / 25, "ball", confidence,
                     BoundingBox(x, 100, x + 8, 108), role=role)


def tracker(**options):
    return BallTracker(BallTrackingConfig(**options), frame_width=1000, frame_height=500)


def test_expired_identity_never_restarts_on_stationary_spare_without_reselection():
    model = tracker(require_explicit_reselection_after_loss=True)
    assert model.update([ball(0)], timestamp_seconds=0)
    for frame in range(25, 40):
        assert not model.update([ball(frame, x=500)], timestamp_seconds=frame / 25)
    model.seed_target(ball(40, x=500).bbox, timestamp_seconds=1.6)
    assert model.update([ball(41, x=500)], timestamp_seconds=1.64)


def test_explicit_outside_picture_abstains_until_restart():
    model = tracker()
    model.mark_unavailable()
    assert not model.update([ball(1)], timestamp_seconds=.04)
    model.seed_target(ball(2).bbox, timestamp_seconds=.08)
    assert model.update([ball(3)], timestamp_seconds=.12)


def test_camera_cut_does_not_release_identity_lock():
    model = tracker(require_explicit_reselection_after_loss=True)
    assert model.update([ball(0)], timestamp_seconds=0)
    model.reset()
    assert not model.update([ball(1, x=500)], timestamp_seconds=.04)
    model.seed_target(ball(2, x=500).bbox, timestamp_seconds=.08)
    assert model.update([ball(3, x=500)], timestamp_seconds=.12)


def test_spare_role_is_never_the_match_ball():
    model = tracker()
    assert not model.update([ball(0, role="spare_ball")], timestamp_seconds=0)


def test_frame_local_spare_box_excluded_before_selection():
    model = tracker()
    spare = ball(0, x=120, confidence=.99)
    result = model.update([ball(0), spare], timestamp_seconds=0,
                          spare_ball_boxes=[spare.bbox])
    assert result[0].bbox == ball(0).bbox


def test_weak_partial_observation_continues_but_cannot_start_or_jump():
    config = BallTrackingConfig(high_confidence_start=.74, occlusion_continuation_enabled=True)
    model = BallTracker(config, frame_width=1000, frame_height=500)
    person = Detection("p", 0, 0, "player", .9, BoundingBox(90, 80, 160, 200))
    weak = ball(1, x=101, confidence=.2)
    assert not model.update([weak], timestamp_seconds=.04, participant_detections=[person])
    assert model.update([ball(2)], timestamp_seconds=.08, participant_detections=[person])
    assert model.update([replace(weak, frame_index=3)], timestamp_seconds=.12,
                        participant_detections=[person])
    assert not model.update([ball(4, x=145, confidence=.2)], timestamp_seconds=.16,
                            participant_detections=[person])


def test_partial_rule_does_not_recover_fully_hidden_position_or_old_weak_glimpse():
    model = tracker(high_confidence_start=.74, occlusion_continuation_enabled=True)
    person = Detection("p", 0, 0, "player", .9, BoundingBox(90, 80, 160, 200))
    assert model.update([ball(0)], timestamp_seconds=0)
    assert not model.update([], timestamp_seconds=.04)
    assert not model.update([ball(8, confidence=.2)], timestamp_seconds=.32,
                            participant_detections=[person])
