import json

import pytest

from football_vision.training.dataset import BALL_CATEGORIES, validate_coco_file


def fixture_file(tmp_path, *, visibility="out_of_frame", reviewed=True, declared=True):
    path = tmp_path / "batch.json"
    path.write_text(json.dumps({
        "info": {"annotation_task": "ball", "annotation_status": "reviewed" if reviewed else "unreviewed",
                 "annotation_kind": "reviewed_hard_negative_crops" if declared else "other"},
        "categories": list(BALL_CATEGORIES), "annotations": [],
        "images": [{"id": 1, "file_name": "boot.png", "width": 192, "height": 192,
                    "review_status": "reviewed", "ball_visibility": visibility}],
    }), encoding="utf-8")
    return path


def test_negative_only_requires_explicit_opt_in(tmp_path):
    path = fixture_file(tmp_path)
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_coco_file(path, task="ball")
    assert validate_coco_file(path, task="ball", allow_negative_only=True)["annotations"] == 0


@pytest.mark.parametrize("options", [{"visibility": "occluded"}, {"visibility": "visible_clear"},
                                    {"reviewed": False}, {"declared": False}])
def test_negative_only_rejects_ambiguous_or_unreviewed(tmp_path, options):
    with pytest.raises(ValueError):
        validate_coco_file(fixture_file(tmp_path, **options), task="ball", allow_negative_only=True)
