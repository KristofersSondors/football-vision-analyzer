import numpy as np
import pytest

from football_vision.common.config import CorroboratedDetailConfig, load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.detection.partial_contact_detector import (
    PartialContactDetector,
    normalize_partial_verifier_frame,
)


def ball(identifier="b", box=(20, 20, 25, 25), score=.8):
    return Detection(identifier, 0, 0., "ball", score, BoundingBox(*box), role="ball")


class Detector:
    name = "test"

    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def detect(self, frame, **kwargs):
        self.calls += 1
        return self.detections


class Verifier:
    def __init__(self, score):
        self.score = score

    def score_boxes(self, frame, boxes):
        return [self.score] * len(boxes)


def adapter(primary=(), detail=None, support=None, witness=None, partial_score=.9):
    detail = [ball()] if detail is None else detail
    support = [ball()] if support is None else support
    witness = [ball()] if witness is None else witness
    baseline = CorroboratedDetailDetector(Detector(list(primary)), lambda: Detector(detail),
        lambda: Detector(support), lambda: Detector([]), Verifier(0.))
    contact = Detector(witness)
    return PartialContactDetector(baseline, Verifier(partial_score), lambda: contact), contact


def run(detector):
    return detector.detect(np.zeros((100, 100, 3), np.uint8), frame_index=0, timestamp_seconds=0.)


def test_partial_recovery_needs_spatial_agreement_not_kit_confidence():
    detector, witness = adapter()
    result = run(detector)
    assert len(result) == 1 and witness.calls == 1
    assert result[0].detection_id in detector.last_recovered_detection_ids
    assert detector.statistics["partial_contact_recovered_frames"] == 1
    wrong, _ = adapter(witness=[ball(box=(60, 60, 70, 70), score=.99)])
    assert run(wrong) == []
    no_scale, _ = adapter(support=[])
    assert run(no_scale) == []


def test_primary_is_preserved_and_no_witness_runs():
    primary = ball("primary")
    detector, witness = adapter(primary=[primary])
    assert run(detector) == [primary] and witness.calls == 0
    assert detector.last_recovered_detection_ids == set()


def test_weak_partial_verification_and_competing_objects_abstain():
    detector, witness = adapter(partial_score=.49)
    assert run(detector) == [] and witness.calls == 0
    two = [ball(), ball("other", (60, 60, 65, 65))]
    ambiguous, _ = adapter(detail=two, support=two, witness=two)
    assert run(ambiguous) == []


def test_recorder_cannot_reuse_previous_frame_proposals():
    detector, _ = adapter()
    assert run(detector)
    detector.baseline.primary.detections = [ball("primary-next")]
    assert run(detector)[0].detection_id == "primary-next"
    assert detector.last_recovered_detection_ids == set()


def test_partial_contact_is_disabled_by_default_and_needs_hashes():
    assert not CorroboratedDetailConfig().partial_contact_enabled
    with pytest.raises(ValueError, match="corroborated detail"):
        CorroboratedDetailConfig(partial_contact_enabled=True)
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    preset = load_config(root / "configs/ball-partial-contact-research-v1.json")
    assert preset.corroborated_detail.partial_contact_enabled
    assert preset.field_filter.enabled and preset.ball_tracking.require_on_field_start


def test_partial_canonical_view_preserves_geometry_and_does_not_mutate_native_frame():
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    original = frame.copy()
    canonical = normalize_partial_verifier_frame(frame)
    assert np.array_equal(original, frame)
    assert canonical.shape == frame.shape and canonical.dtype == frame.dtype
    assert canonical is not frame
    with pytest.raises(ValueError, match="normalization"):
        CorroboratedDetailConfig(partial_contact_jpeg_normalization=True)
