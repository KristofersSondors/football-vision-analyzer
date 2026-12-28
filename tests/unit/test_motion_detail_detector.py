import numpy as np
import pytest

from football_vision.common.config import DetectorConfig, MotionDetailConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.motion_detail_detector import MotionDetailDetector


class FakeDetector:
    name = "fake-observation-source"

    def __init__(self):
        self.calls = []

    def detect(self,frame,*,frame_index,timestamp_seconds):
        self.calls.append((frame.shape[:2],frame_index))
        full = frame.shape[:2] == (1080,1920)
        if full and frame_index >= 2:
            return []
        score = .8 if full else (.7 if frame.shape[0] == 320 else .4)
        return [Detection(f"real-{frame_index}",frame_index,timestamp_seconds,"ball",score,
                          BoundingBox(20,30,30,40),role="ball")]


class FakeVerifier:
    def score_boxes(self,frame,boxes):
        return [.9]*len(boxes)


def test_adapter_is_lazy_and_emits_actual_crop_score_not_prediction():
    detector = FakeDetector()
    wrapped = MotionDetailDetector(detector,FakeVerifier())
    frame = np.zeros((1080,1920,3),np.uint8)
    for idx in (0,1):
        output = wrapped.detect(frame,frame_index=idx,timestamp_seconds=idx*.04)
        assert output[0].detection_id == f"real-{idx}"
    assert len(detector.calls) == 2
    output = wrapped.detect(frame,frame_index=2,timestamp_seconds=.08)
    assert output[0].confidence == .7
    assert "motion-detail" in output[0].detection_id
    assert detector.calls[-2:] == [((320,320),2),((640,640),2)]
    assert wrapped.statistics["recovered_frames"] == 1


def test_reset_discards_motion_search_history():
    detector = FakeDetector()
    wrapped = MotionDetailDetector(detector,FakeVerifier())
    frame = np.zeros((1080,1920,3),np.uint8)
    for idx in (0,1):
        wrapped.detect(frame,frame_index=idx,timestamp_seconds=idx*.04)
    wrapped.reset()
    assert wrapped.detect(frame,frame_index=2,timestamp_seconds=.08) == []
    assert len(detector.calls) == 3


def test_research_mode_cannot_silently_load_unbound_or_incompatible_weights(tmp_path):
    with pytest.raises(ValueError,match="ball-only"):
        MotionDetailDetector.from_config(None,MotionDetailConfig())
    checkpoint = tmp_path/"weights.pth"
    checkpoint.write_bytes(b"not weights")
    detector = DetectorConfig(checkpoint_path=str(checkpoint),expected_class_names=["ball"],
                              inference_resolution=896,class_map={0:"ball"},threshold=.5)
    with pytest.raises(ValueError,match="checksum"):
        MotionDetailDetector.from_config(detector,MotionDetailConfig())


def test_opt_in_requires_all_artifact_hashes():
    assert not MotionDetailConfig().enabled
    with pytest.raises(ValueError,match="SHA-256"):
        MotionDetailConfig(enabled=True)
