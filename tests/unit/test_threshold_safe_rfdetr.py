import numpy as np
import pytest

from football_vision.common.config import DetectorConfig
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.detection.threshold_safe_rfdetr import (
    ThresholdSafeRFDETRDetector,
    _PredictionFloorGuard,
    retrieval_floor,
)


def test_half_precision_strict_filter_loses_an_eligible_bin_without_guard():
    score = np.array([0.35009765625], dtype=np.float16)
    assert float(score[0]) >= 0.35
    assert not (score > 0.35)[0]
    assert (score > retrieval_floor(0.35))[0]


@pytest.mark.parametrize("threshold", [0.05, 0.1, 0.15, 0.3, 0.35, 0.45, 0.65, 0.99])
def test_guard_retrieves_every_eligible_half_bin(threshold):
    scores = np.arange(65536, dtype=np.uint16).view(np.float16)
    valid = np.isfinite(scores) & (scores.astype(np.float64) >= threshold) & (scores <= 1)
    assert np.all((scores > retrieval_floor(threshold))[valid])


@pytest.mark.parametrize("threshold", [0, 1, -0.1, np.nan, np.inf])
def test_invalid_floor_cannot_silently_lower_cutoffs(threshold):
    with pytest.raises(ValueError):
        retrieval_floor(threshold)


def test_final_adapter_filter_rejects_extra_retrieved_rows_without_changing_scores():
    class Results:
        xyxy = np.array([[0, 0, 10, 30], [20, 0, 30, 30]])
        confidence = np.array([0.35009765625, 0.349853515625])
        class_id = np.array([0, 0])

    class Model:
        def predict(self, image, *, threshold):
            assert threshold < 0.35
            return Results()

    detector = object.__new__(ThresholdSafeRFDETRDetector)
    detector._config = DetectorConfig(class_map={0: "player"}, class_thresholds={0: 0.35})
    detector._model = _PredictionFloorGuard(Model())
    rows = RFDETRDetector._predict_detections(
        detector,
        np.zeros((100, 100, 3), np.uint8),
        frame_width=100,
        frame_height=100,
        frame_index=0,
        timestamp_seconds=0,
    )
    assert len(rows) == 1
    assert rows[0].confidence == 0.35009765625
    assert rows[0].track_id is None
