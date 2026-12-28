import json

import pytest

from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.review_overlay import corrected_batch_contents


def _fixture(tmp_path):
    original_dir = tmp_path / "original"
    correction_dir = tmp_path / "correction"
    fork_dir = tmp_path / "fork"
    for directory in (original_dir, correction_dir, fork_dir):
        (directory / "images").mkdir(parents=True)
    original = dict(
        info=dict(source_sha256="a" * 64, source_match_id="match-a"),
        images=[dict(id=7, file_name="source.jpg", width=100, height=80,
                     source_frame_index=12, ball_visibility="occluded")],
        annotations=[], categories=[dict(id=1, name="ball")],
    )
    correction = dict(
        info={},
        images=[dict(id=2, file_name="copied.jpg", width=100, height=80,
                     source_frame_index=12, ball_visibility="visible_partial",
                     prior_train_image_id=99, prior_reviewed_visibility="occluded")],
        annotations=[dict(id=1, image_id=2, category_id=1, bbox=[10, 20, 7, 8],
                          area=56, iscrowd=0)],
        categories=[dict(id=1, name="ball")],
    )
    original_path = original_dir / "annotations.reviewed.coco.json"
    correction_path = correction_dir / "annotations.reviewed.coco.json"
    original_path.write_text(json.dumps(original), encoding="utf-8")
    correction_path.write_text(json.dumps(correction), encoding="utf-8")
    (correction_dir / "review-state.json").write_text("{}", encoding="utf-8")
    for path in (original_dir / "images/source.jpg", correction_dir / "images/copied.jpg",
                 fork_dir / "images/source.jpg"):
        path.write_bytes(b"same image bytes")
    mapping = [{"parent_image_id": 7, "review_image_id": 2, "train_image_id": 99}]
    mapping_path = fork_dir / "selection-audit.json"
    mapping_path.write_text(json.dumps({"mappings": mapping}), encoding="utf-8")
    images, annotations = corrected_batch_contents(original, correction, mapping)
    fork = dict(info={**original["info"], "review_overlay": dict(
        parent_labels_path=str(original_path), parent_labels_sha256=sha256_file(original_path),
        correction_labels_path=str(correction_path),
        correction_labels_sha256=sha256_file(correction_path),
        correction_state_sha256=sha256_file(correction_dir / "review-state.json"),
        mapping_path=str(mapping_path), mapping_sha256=sha256_file(mapping_path))},
        images=images, annotations=annotations, categories=original["categories"])
    fork_path = fork_dir / "annotations.reviewed.coco.json"
    fork_path.write_text(json.dumps(fork), encoding="utf-8")
    return fork_path, fork


def test_review_overlay_replaces_negative_without_duplicate(tmp_path):
    path, fork = _fixture(tmp_path)
    _verify_review_export(path)
    assert len(fork["images"]) == 1
    assert fork["images"][0]["ball_visibility"] == "visible_partial"
    assert len(fork["annotations"]) == 1
    assert fork["annotations"][0]["image_id"] == 7


@pytest.mark.parametrize("change", ["box", "parent", "review", "image", "mapping"])
def test_review_overlay_rejects_changed_evidence(tmp_path, change):
    path, fork = _fixture(tmp_path)
    overlay = fork["info"]["review_overlay"]
    if change == "box":
        fork["annotations"][0]["bbox"][0] = 99
        path.write_text(json.dumps(fork), encoding="utf-8")
    elif change == "parent":
        (path.parent.parent / "original/annotations.reviewed.coco.json").write_text("{}")
    elif change == "review":
        (path.parent.parent / "correction/review-state.json").write_text('{"changed":true}')
    elif change == "image":
        (path.parent / "images/source.jpg").write_bytes(b"different")
    elif change == "mapping":
        (path.parent / "selection-audit.json").write_text('{"mappings":[]}')
    assert overlay
    with pytest.raises((ValueError, KeyError)):
        _verify_review_export(path)
