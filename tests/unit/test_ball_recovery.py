from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.ball_recovery import (
    BallRecoveryConfig,
    bounded_gaps,
    recover_frame,
    supported_recoveries,
)


def ball(index, x=496, confidence=0.9):
    return Detection(
        detection_id=f"ball-{index}",
        frame_index=index,
        timestamp_seconds=index / 25,
        label="ball",
        confidence=confidence,
        bbox=BoundingBox(x, 296, x + 8, 304),
        track_id=1000000,
        role="ball",
    )


class CropDetector:
    def __init__(self, detections):
        self.detections = detections
        self.shapes = []

    def detect(self, frame, *, frame_index, timestamp_seconds):
        self.shapes.append(frame.shape)
        return [
            replace(item, frame_index=frame_index, timestamp_seconds=timestamp_seconds)
            for item in self.detections
        ]


def recover(detector):
    return recover_frame(
        np.zeros((600, 1000, 3), np.uint8),
        detector=detector,
        left=ball(0),
        right=ball(3),
        frame_index=1,
        timestamp_seconds=0.04,
        config=BallRecoveryConfig(),
    )


def test_empty_detector_does_not_turn_interpolation_into_a_ball():
    selected, candidates = recover(CropDetector([]))
    assert selected is None and candidates == []


def test_lower_crop_threshold_does_not_weaken_explicit_anchor_requirement():
    config = BallRecoveryConfig(minimum_confidence=0.3, minimum_anchor_confidence=0.8)
    assert (
        bounded_gaps([ball(0, confidence=0.7), ball(3)], stride=1, cuts=set(), config=config) == []
    )
    assert len(bounded_gaps([ball(0), ball(3)], stride=1, cuts=set(), config=config)) == 1
    local = replace(ball(1, confidence=0.4), bbox=BoundingBox(252, 252, 260, 260))
    selected, _ = recover_frame(
        np.zeros((600, 1000, 3), np.uint8),
        detector=CropDetector([local]),
        left=ball(0),
        right=ball(3),
        frame_index=1,
        timestamp_seconds=0.04,
        config=config,
    )
    assert selected is not None and selected.confidence == 0.4


@pytest.mark.parametrize("value", [0, 1, -1, float("nan"), float("inf")])
def test_invalid_anchor_confidence_is_rejected(value):
    with pytest.raises(ValueError):
        BallRecoveryConfig(minimum_anchor_confidence=value)


def test_crop_detection_is_mapped_to_actual_original_pixels():
    local = replace(ball(1), bbox=BoundingBox(252, 252, 260, 260))
    detector = CropDetector([local])
    selected, candidates = recover(detector)
    assert detector.shapes == [(512, 512, 3)]
    assert selected.bbox == ball(1).bbox
    assert selected.confidence == local.confidence
    assert selected.detection_id.startswith("recovery-")
    assert candidates == [selected]


@pytest.mark.parametrize(
    "box",
    [BoundingBox(400, 252, 408, 260), BoundingBox(0, 252, 8, 260), BoundingBox(240, 240, 280, 280)],
)
def test_distant_spare_crop_edge_and_oversized_candidate_rejected(box):
    selected, _ = recover(CropDetector([replace(ball(1), bbox=box)]))
    assert selected is None


def test_low_confidence_candidate_not_promoted():
    selected, _ = recover(
        CropDetector([replace(ball(1, confidence=0.5), bbox=BoundingBox(252, 252, 260, 260))])
    )
    assert selected is None


def test_no_recovery_across_cut_long_gap_different_id_or_weak_anchor():
    config = BallRecoveryConfig()
    assert bounded_gaps([ball(0), ball(3)], stride=1, cuts=set(), config=config)
    assert not bounded_gaps([ball(0), ball(3)], stride=1, cuts={2}, config=config)
    assert not bounded_gaps([ball(0), ball(30)], stride=1, cuts=set(), config=config)
    assert not bounded_gaps(
        [ball(0), replace(ball(3), track_id=2)], stride=1, cuts=set(), config=config
    )
    assert not bounded_gaps([ball(0), ball(3, confidence=0.5)], stride=1, cuts=set(), config=config)


def test_duplicate_anchor_frames_rejected():
    with pytest.raises(ValueError, match="at most one"):
        bounded_gaps([ball(0), ball(0)], stride=1, cuts=set(), config=BallRecoveryConfig())


def test_isolated_crop_hallucination_does_not_survive_without_anchor_chain():
    assert (
        supported_recoveries(
            [ball(4)],
            left=ball(0),
            right=ball(8),
            stride=1,
            diagonal=1200,
            config=BallRecoveryConfig(),
        )
        == []
    )


def test_stationary_chain_and_single_missing_frame_supported():
    for right, proposed in [(2, [ball(1)]), (3, [ball(1), ball(2)])]:
        assert (
            supported_recoveries(
                proposed,
                left=ball(0),
                right=ball(right),
                stride=1,
                diagonal=1200,
                config=BallRecoveryConfig(),
            )
            == proposed
        )


def test_two_equally_plausible_separated_balls_remain_ambiguous():
    candidates = [replace(ball(1), bbox=BoundingBox(x, 252, x + 8, 260)) for x in (242, 262)]
    selected, _ = recover(CropDetector(candidates))
    assert selected is None


def test_extended_gap_is_explicit_and_still_requires_two_anchors_and_no_cut():
    anchors = [ball(0), ball(25)]
    assert not bounded_gaps(anchors, stride=1, cuts=set(), config=BallRecoveryConfig())
    extended = BallRecoveryConfig(maximum_gap_seconds=1.2)
    assert bounded_gaps(anchors, stride=1, cuts=set(), config=extended) == [tuple(anchors)]
    assert not bounded_gaps(anchors, stride=1, cuts={12}, config=extended)
    assert not bounded_gaps(anchors[:1], stride=1, cuts=set(), config=extended)


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_gap_limit_rejects_invalid_values(duration):
    with pytest.raises(ValueError):
        BallRecoveryConfig(maximum_gap_seconds=duration)


def test_proportional_search_has_consistent_context_across_video_resolutions():
    config = BallRecoveryConfig(crop_width_ratio=0.4)
    assert config.crop_pixels(1920) == 768
    assert config.crop_pixels(1280) == 512
    assert config.crop_pixels(40) == 32
    assert BallRecoveryConfig(crop_size=768).crop_pixels(1280) == 768


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_crop_ratio_rejected(ratio):
    with pytest.raises(ValueError):
        BallRecoveryConfig(crop_width_ratio=ratio)
