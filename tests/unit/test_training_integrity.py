from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pytest

from football_vision.training.integrity import verify_frozen_dataset


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    registry_path = tmp_path / "registry.json"
    registry = {"annotation_task": "ball", "splits": {}}
    manifest = {"annotation_task": "ball", "materialized_splits": ["train", "valid"],
                "splits": {}}
    ledger = []
    for index, split in enumerate(("train", "valid")):
        batch_name = f"batch-{split}"
        batch = tmp_path / batch_name
        batch.mkdir()
        folder = root / split
        folder.mkdir()
        image_path = folder / "frame.png"
        cv2.imwrite(str(image_path), np.full((12, 16, 3), index * 70, dtype=np.uint8))
        data = {"images": [{"id": 1, "file_name": "frame.png", "width": 16, "height": 12}],
                "annotations": [{"id": 1}]}
        annotation = folder / "_annotations.coco.json"
        annotation.write_text(json.dumps(data), encoding="utf-8")
        reviewed = batch / "annotations.reviewed.coco.json"
        reviewed.write_bytes(annotation.read_bytes())
        source = {"batch_dir": batch_name, "source_sha256": str(index) * 64,
                  "parent_source_sha256": str(index) * 64, "source_match_id": split}
        registry["splits"][split] = {"batches": [source]}
        source_manifest = {key: value for key, value in source.items() if key != "batch_dir"}
        source_manifest.update(source_batch_dir=batch_name,
                               source_reviewed_annotations_sha256=_digest(reviewed))
        manifest["splits"][split] = {
            "output_annotations": f"{split}/_annotations.coco.json",
            "output_annotations_sha256": _digest(annotation),
            "images": 1, "annotations": 1, "source_batches": [source_manifest],
            "files": [{"file_name": "frame.png", "sha256": _digest(image_path),
                       "size_bytes": image_path.stat().st_size}],
        }
        ledger.extend([(_digest(image_path), f"{split}/frame.png"),
                       (_digest(annotation), f"{split}/_annotations.coco.json")])
    # Test must remain unopened even if a registry points at a nonexistent batch.
    registry["splits"]["test"] = {"locked": True, "batch_dir": "nonexistent-locked-test"}
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    manifest["source_registry_sha256"] = _digest(registry_path)
    manifest_path = root / "dataset-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    ledger.append((_digest(manifest_path), "dataset-manifest.json"))
    (root / "checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for digest, name in ledger), encoding="utf-8"
    )
    return root, registry_path


def _verify(root, registry, tmp_path):
    return verify_frozen_dataset(root, registry_path=registry, project_root=tmp_path, task="ball")


def test_frozen_dataset_checks_selected_files_without_opening_locked_test(tmp_path):
    root, registry = _fixture(tmp_path)
    result = _verify(root, registry, tmp_path)
    assert result["status"] == "verified"
    assert list(result["splits"]) == ["train", "valid"]
    assert result["splits"]["train"]["images_checked"] == 1


@pytest.mark.parametrize("target", ["image", "annotation", "manifest", "registry", "reviewed"])
def test_changed_data_or_provenance_blocks_training(tmp_path, target):
    root, registry = _fixture(tmp_path)
    paths = {
        "image": root / "train/frame.png",
        "annotation": root / "train/_annotations.coco.json",
        "manifest": root / "dataset-manifest.json",
        "registry": registry,
        "reviewed": tmp_path / "batch-train/annotations.reviewed.coco.json",
    }
    path = paths[target]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum|changed"):
        _verify(root, registry, tmp_path)


def test_ledger_cannot_repeat_or_hide_selected_files(tmp_path):
    root, registry = _fixture(tmp_path)
    ledger = root / "checksums.sha256"
    ledger.write_text(ledger.read_text() + "0" * 64 + "  train/extra.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected selected-split"):
        _verify(root, registry, tmp_path)


def test_safe_paths_cannot_escape_dataset(tmp_path):
    from football_vision.training.integrity import _contained_file

    (tmp_path / "private.txt").write_text("private")
    root = tmp_path / "dataset"
    root.mkdir()
    with pytest.raises(ValueError, match="escapes"):
        _contained_file(root, "../private.txt")


def test_changed_saved_review_cannot_silently_train_an_old_export(tmp_path):
    from football_vision.training.integrity import _verify_review_export

    original = tmp_path / "annotations.coco.json"
    original.write_text("{}", encoding="utf-8")
    digest = _digest(original)
    reviewed = tmp_path / "annotations.reviewed.coco.json"
    reviewed.write_text(json.dumps({
        "info": {"review_tool": "football-vision-ball-review-v1",
                 "source_annotations_sha256": digest},
        "images": [{"id": 1, "ball_visibility": "visible_clear"}],
        "annotations": [{"image_id": 1, "bbox": [1, 2, 3, 4]}],
    }), encoding="utf-8")
    state_path = tmp_path / "review-state.json"
    state = {"source_annotations_sha256": digest,
             "reviews": {"1": {"visibility": "visible_clear", "bbox": [1, 2, 3, 4]}}}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    _verify_review_export(reviewed)
    state["reviews"]["1"]["bbox"] = [9, 2, 3, 4]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="Saved review differs"):
        _verify_review_export(reviewed)


@pytest.mark.parametrize("field,value", [("spare_balls", [[8, 8, 3, 3]]), ("play_state", "restart"), ("ball_context", "feet_contact")])
def test_changed_identity_labels_cannot_silently_use_old_export(tmp_path, field, value):
    from football_vision.training.integrity import _verify_review_export
    original = tmp_path / "annotations.coco.json"
    original.write_text("{}", encoding="utf-8")
    digest = _digest(original)
    labels = tmp_path / "annotations.reviewed.coco.json"
    labels.write_text(json.dumps({
        "info": {"review_tool": "football-vision-ball-review-v1", "source_annotations_sha256": digest},
        "images": [{"id": 1, "ball_visibility": "visible_clear"}],
        "annotations": [{"image_id": 1, "bbox": [1, 2, 3, 4]}],
    }), encoding="utf-8")
    state = {"source_annotations_sha256": digest,
             "reviews": {"1": {"visibility": "visible_clear", "bbox": [1, 2, 3, 4], field: value}}}
    (tmp_path / "review-state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="Saved review differs"):
        _verify_review_export(labels)
