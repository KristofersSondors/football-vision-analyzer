from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)


def test_penalty_mark_is_counted_when_not_a_real_ball():
    coco = {"images": [{"id": 1}], "annotations": [{"image_id": 1, "bbox": [100, 100, 10, 10]}]}
    prediction = {"image_id": 1, "score": 0.9, "bbox": [200, 200, 10, 10]}
    hazard = {"image_id": 1, "kind": "penalty_mark", "bbox": [200, 200, 10, 10]}
    result = audit_ball_confusers(coco, [prediction], [hazard])
    assert result["false_object_overlap_counts"] == {"penalty_mark": 1}


def test_real_ball_on_penalty_mark_is_not_a_false_positive():
    coco = {"images": [{"id": 1}], "annotations": [{"image_id": 1, "bbox": [200, 200, 10, 10]}]}
    prediction = {"image_id": 1, "score": 0.9, "bbox": [200, 200, 10, 10]}
    hazard = {"image_id": 1, "kind": "penalty_mark", "bbox": [200, 200, 10, 10]}
    assert not audit_ball_confusers(coco, [prediction], [hazard])["false_detections"]


def test_negative_frame_and_duplicate_match_are_audited():
    coco = {
        "images": [{"id": 1}, {"id": 2}],
        "annotations": [{"image_id": 1, "bbox": [20, 20, 10, 10]}],
    }
    predictions = [
        {"image_id": i, "score": score, "bbox": [20, 20, 10, 10]}
        for i, score in [(1, 0.9), (1, 0.8), (2, 0.9)]
    ]
    result = audit_ball_confusers(coco, predictions, [])
    assert len(result["false_detections"]) == 2


def test_external_screen_does_not_invent_reviewed_visibility_states():
    coco = {"images": [{"id": 1}], "annotations": [{"image_id": 1, "bbox": [20, 20, 10, 10]}]}
    result = summarize_published_box_matches(
        coco, [{"image_id": 1, "score": 0.8, "bbox": [20, 20, 10, 10]}]
    )
    assert result["publisher_box_matches"] == 1 and result["labels_unverified"]
    assert "ball_visibility" not in coco["images"][0]
