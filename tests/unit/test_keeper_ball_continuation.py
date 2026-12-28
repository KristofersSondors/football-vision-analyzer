"""Visible hand-held detections must not require movement or invented positions."""
from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.ball import BallTracker


def detection(frame, *, ball=True, confidence=.6, x=110, y=135):
    return Detection(str(frame)+str(ball),frame,frame/25,
        'ball' if ball else 'player',confidence,
        BoundingBox(x,y,x+8,y+8) if ball else BoundingBox(100,100,150,200))


def tracker():
    return BallTracker(BallTrackingConfig(enabled=True,minimum_confidence=.5,
        high_confidence_start=.74,low_confidence_player_overlap_threshold=.35,
        foot_zone_reacquisition_minimum_confidence=.74),frame_width=3840,frame_height=1906)


def test_stationary_visible_ball_inside_keeper_box_continues():
    model=tracker()
    for frame in range(15):
        ball=detection(frame,confidence=.8 if frame==0 else .6)
        result=model.update([ball],timestamp_seconds=frame/25,
                            participant_detections=[detection(frame,ball=False)])
        assert len(result)==1
        assert result[0].bbox==ball.bbox


def test_fully_hidden_ball_emits_no_observed_position():
    model=tracker()
    model.update([detection(0,confidence=.8)],timestamp_seconds=0)
    assert model.update([],timestamp_seconds=.04,
                        participant_detections=[detection(1,ball=False)])==[]


def test_low_confidence_boot_reacquisition_still_blocked():
    model=tracker()
    model.update([detection(0,confidence=.8,y=185)],timestamp_seconds=0)
    assert model.update([detection(5,confidence=.6,y=185)],timestamp_seconds=.2,
                        participant_detections=[detection(5,ball=False)])==[]
