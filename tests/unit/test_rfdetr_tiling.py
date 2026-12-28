from types import SimpleNamespace

import numpy as np
import pytest

from football_vision.common.config import DetectorConfig
from football_vision.detection.rfdetr import RFDETRDetector, _tile_bounds


def _predictions(
    boxes: list[list[float]], confidences: list[float], class_ids: list[int]
) -> SimpleNamespace:
    return SimpleNamespace(
        xyxy=np.asarray(boxes, dtype=np.float32).reshape((-1, 4)),
        confidence=np.asarray(confidences, dtype=np.float32),
        class_id=np.asarray(class_ids, dtype=np.int64),
    )


class _FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], float]] = []

    def predict(self, image: np.ndarray, *, threshold: float) -> SimpleNamespace:
        self.calls.append((image.shape, threshold))
        call_index = len(self.calls) - 1
        if call_index == 0:
            return _predictions(
                [[10, 10, 30, 50], [95, 45, 105, 55]],
                [0.9, 0.3],
                [1, 37],
            )
        if call_index == 1:
            return _predictions(
                [[5, 5, 15, 35], [95, 45, 105, 55]],
                [0.8, 0.4],
                [1, 37],
            )
        if call_index == 2:
            return _predictions([[15, 45, 25, 55]], [0.35], [37])
        return _predictions([], [], [])


def test_tile_bounds_use_full_frame_relative_overlap() -> None:
    assert _tile_bounds(
        frame_width=200,
        frame_height=100,
        rows=2,
        columns=2,
        overlap_ratio=0.20,
    ) == [
        (0, 0, 120, 60),
        (80, 0, 200, 60),
        (0, 40, 120, 100),
        (80, 40, 200, 100),
    ]


def test_tiled_inference_keeps_full_pass_and_maps_only_selected_class() -> None:
    detector = object.__new__(RFDETRDetector)
    detector._config = DetectorConfig(
        class_map={1: "player", 37: "ball"},
        class_thresholds={1: 0.05, 37: 0.15},
        tiled_class_ids=[37],
        tile_rows=2,
        tile_columns=2,
        tile_overlap_ratio=0.20,
    )
    detector._model = _FakeModel()

    detections = detector.detect(
        np.zeros((100, 200, 3), dtype=np.uint8),
        frame_index=7,
        timestamp_seconds=0.28,
    )

    assert len(detector._model.calls) == 5
    assert detector._model.calls[0] == ((100, 200, 3), 0.05)
    assert detector._model.calls[1:] == [((60, 120, 3), 0.15)] * 4
    assert [detection.label for detection in detections] == [
        "player",
        "ball",
        "ball",
        "ball",
    ]
    assert [detection.detection_id for detection in detections] == [
        "f00000007-d000",
        "f00000007-d001",
        "f00000007-tile00-d001",
        "f00000007-tile01-d000",
    ]
    assert [
        (
            detection.bbox.x1,
            detection.bbox.y1,
            detection.bbox.x2,
            detection.bbox.y2,
        )
        for detection in detections[1:]
    ] == [
        (95.0, 45.0, 105.0, 55.0),
        (95.0, 45.0, 105.0, 55.0),
        (95.0, 45.0, 105.0, 55.0),
    ]


def test_tile_predictions_cannot_extend_into_unobserved_neighbor_pixels() -> None:
    detector = object.__new__(RFDETRDetector)
    detector._config = DetectorConfig(class_map={0: "ball"})
    detector._model = SimpleNamespace(
        predict=lambda image, threshold: _predictions(
            [[-5, 5, 5, 15], [95, 5, 110, 15], [110, 5, 120, 15],
             [float("nan"), 5, 20, 15], [10, 5, 10, 15]],
            [0.9] * 5, [0] * 5,
        )
    )
    result = detector._predict_detections(
        np.zeros((50, 100, 3), dtype=np.uint8), frame_width=200, frame_height=100,
        frame_index=0, timestamp_seconds=0.0, x_offset=50, y_offset=25,
    )
    assert [(item.bbox.x1, item.bbox.x2) for item in result] == [(50, 55), (145, 150)]
    assert [(item.bbox.y1, item.bbox.y2) for item in result] == [(30, 40), (30, 40)]


def test_tile_grid_does_not_generate_empty_images() -> None:
    with pytest.raises(ValueError, match="more rows or columns"):
        _tile_bounds(frame_width=2, frame_height=2, rows=3, columns=2, overlap_ratio=0)


@pytest.mark.parametrize("full_visible", [True, False])
def test_ball_tiled_fallback_only_searches_when_full_frame_is_missing(full_visible: bool) -> None:
    class FakeBallModel:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def predict(self, image: np.ndarray, *, threshold: float) -> SimpleNamespace:
            self.calls.append(threshold)
            index = len(self.calls) - 1
            if index == 0 and full_visible:
                return _predictions([[10, 10, 20, 20]], [0.8], [0])
            if index == 1 and not full_visible:
                return _predictions([[10, 10, 20, 20]], [0.79], [0])
            if index == 2 and not full_visible:
                return _predictions([[10, 10, 20, 20]], [0.76], [0])
            return _predictions([], [], [])

    detector = object.__new__(RFDETRDetector)
    detector._config = DetectorConfig(
        class_map={0: "ball"},
        threshold=0.6,
        class_thresholds={0: 0.6},
        tiled_class_ids=[0],
        tiled_fallback_threshold=0.74,
    )
    detector._model = FakeBallModel()
    result = detector.detect(
        np.zeros((100, 200, 3), dtype=np.uint8),
        frame_index=7,
        timestamp_seconds=0.28,
    )
    assert len(result) == 1
    if full_visible:
        assert result[0].detection_id == "f00000007-d000"
        assert detector._model.calls == [0.6]
    else:
        assert result[0].detection_id == "f00000007-tile00-d000"
        assert detector._model.calls == [0.6, 0.74, 0.74, 0.74, 0.74]


def test_ball_tiled_fallback_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="ball-only"):
        DetectorConfig(class_map={0: "player"}, tiled_class_ids=[0], tiled_fallback_threshold=0.74)
    with pytest.raises(ValueError, match="lower tile threshold"):
        DetectorConfig(
            class_map={0: "ball"},
            threshold=0.8,
            tiled_class_ids=[0],
            tiled_fallback_threshold=0.74,
        )


def test_custom_checkpoint_rejects_coco_style_class_index(tmp_path, monkeypatch) -> None:
    import rfdetr

    checkpoint = tmp_path / "ball.pth"
    checkpoint.write_bytes(b"test-checkpoint")
    monkeypatch.setattr(
        rfdetr.RFDETR, "from_checkpoint",
        lambda *args, **kwargs: SimpleNamespace(class_names=["ball"]),
    )
    with pytest.raises(RuntimeError, match="zero-based class IDs"):
        RFDETRDetector(DetectorConfig(
            checkpoint_path=str(checkpoint), expected_class_names=["ball"],
            class_map={1: "ball"},
        ))
