from scripts.evaluate_sparse_ball_tracks import iou_xywh_xyxy, score


def test_iou_xywh_xyxy_matches_exact_and_disjoint_boxes() -> None:
    box = {"x1": 10, "y1": 20, "x2": 20, "y2": 30}
    assert iou_xywh_xyxy([10, 20, 10, 10], box) == 1.0
    assert iou_xywh_xyxy([30, 20, 10, 10], box) == 0.0


def test_score_counts_wrong_position_as_false_positive_and_miss() -> None:
    annotations = {
        "images": [
            {"id": 1, "source_frame_index": 5, "ball_visibility": "visible_clear"},
            {"id": 2, "source_frame_index": 6, "ball_visibility": "visible_partial"},
            {"id": 3, "source_frame_index": 7, "ball_visibility": "occluded"},
            {"id": 4, "source_frame_index": 8, "ball_visibility": "occluded"},
        ],
        "annotations": [
            {"image_id": 1, "bbox": [10, 10, 5, 5]},
            {"image_id": 2, "bbox": [10, 10, 5, 5]},
        ],
    }
    detections = [
        {"label": "ball", "track_id": 1000, "frame_index": 0,
         "bbox": {"x1": 10, "y1": 10, "x2": 15, "y2": 15}},
        {"label": "ball", "track_id": 1000, "frame_index": 1,
         "bbox": {"x1": 40, "y1": 40, "x2": 45, "y2": 45}},
        {"label": "ball", "track_id": 1000, "frame_index": 2,
         "bbox": {"x1": 40, "y1": 40, "x2": 45, "y2": 45}},
    ]
    result = score(annotations, detections, first_frame=5, frame_count=4)
    assert (result["true_positives"], result["false_positives"], result["false_negatives"]) == (1, 2, 1)
    assert result["outcomes"] == {
        "correct": 1, "wrong_position": 1, "missed": 0,
        "false_alarm": 1, "correct_absence": 1,
    }
