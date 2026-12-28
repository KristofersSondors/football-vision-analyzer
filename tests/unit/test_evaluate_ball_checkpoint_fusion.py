from scripts.evaluate_ball_checkpoint_fusion import screen


def test_rescue_is_used_only_when_new_model_has_no_accepted_ball() -> None:
    annotations = {
        "categories": [{"id": 1, "name": "ball"}],
        "images": [
            {"id": 1, "width": 100, "height": 100, "ball_visibility": "visible_clear"},
            {"id": 2, "width": 100, "height": 100, "ball_visibility": "visible_clear"},
        ],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10]},
            {"image_id": 2, "category_id": 1, "bbox": [20, 20, 10, 10]},
        ],
    }
    new = {1: {"image_id": 1, "category_id": 1, "score": 0.6, "bbox": [10, 10, 10, 10]}}
    old = {
        1: {"image_id": 1, "category_id": 1, "score": 0.99, "bbox": [50, 50, 10, 10]},
        2: {"image_id": 2, "category_id": 1, "score": 0.9, "bbox": [20, 20, 10, 10]},
    }

    result = screen(
        annotations, new, old, new_threshold=0.5, old_rescue_threshold=0.85
    )

    assert result["true_positives"] == 2
    assert result["false_positives"] == 0
    assert result["rescue_images"] == [2]
