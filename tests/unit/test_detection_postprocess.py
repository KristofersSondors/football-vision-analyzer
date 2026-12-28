from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms


def _detection(
    detection_id: str,
    label: str,
    confidence: float,
    box: tuple[float, float, float, float],
) -> Detection:
    return Detection(
        detection_id=detection_id,
        frame_index=0,
        timestamp_seconds=0.0,
        label=label,
        confidence=confidence,
        bbox=BoundingBox(*box),
    )


def test_class_aware_nms_keeps_best_duplicate_and_does_not_mix_classes() -> None:
    detections = [
        _detection("player-best", "player", 0.9, (10, 10, 30, 50)),
        _detection("player-duplicate", "player", 0.6, (11, 11, 31, 51)),
        _detection("ball", "ball", 0.7, (11, 11, 31, 51)),
    ]

    result = class_aware_nms(detections, iou_threshold=0.65)

    assert [item.detection_id for item in result] == ["ball", "player-best"]
