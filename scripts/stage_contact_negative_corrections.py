"""Replace three contradictory train negatives with the user's corrected positives.

Preserves every original reviewed batch and the Chelsea/Watford held-out splits.
The derived registry substitutes audited copies of affected source batches;
it never appends duplicate frames with conflicting labels.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import (
    _verify_review_export, sha256_file, verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic
from football_vision.training.review_overlay import corrected_batch_contents


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/annotations/contact-training-round-v1/training-splits.json"
MANIFEST = ROOT / "data/processed/football-ball-contact-v1/dataset-manifest.json"
TRAIN_LABELS = ROOT / "data/processed/football-ball-contact-v1/train/_annotations.coco.json"
REVIEW = ROOT / "data/annotations/contact-train-negative-recheck-38-v1"
ROUND = ROOT / "data/annotations/contact-negative-corrections-3-v1"
DATASET = ROOT / "data/processed/football-ball-contact-negative-corrections-3-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-contact-negative-corrections-3-v1.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-contact-v1.json"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"


def main() -> None:
    if any(path.exists() for path in (ROUND, DATASET, CONFIG)):
        raise FileExistsError("Correction experiment exists; refusing to overwrite it")
    review_path = (REVIEW / "annotations.reviewed.coco.json").resolve()
    _verify_review_export(review_path)
    counts = validate_coco_file(review_path, task="ball", require_reviewed=True)
    if counts != {"images": 38, "annotations": 3, "ball": 3}:
        raise ValueError(f"Unexpected corrected review counts: {counts}")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    reviewed_images = {item["id"]: item for item in review["images"]}
    train = json.loads(TRAIN_LABELS.read_text(encoding="utf-8"))
    train_images = {item["id"]: item for item in train["images"]}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    registry = json.loads(BASE.read_text(encoding="utf-8"))
    held_out = copy.deepcopy({key: registry["splits"][key] for key in ("valid", "test")})
    sources = manifest["splits"]["train"]["source_batches"]
    groups: dict[str, list[dict[str, int]]] = defaultdict(list)
    for annotation in review["annotations"]:
        item = reviewed_images[annotation["image_id"]]
        train_id = int(item["prior_train_image_id"])
        train_image = train_images[train_id]
        if (train_image["ball_visibility"] != item["prior_reviewed_visibility"]
                or train_image["file_name"] != item["file_name"]):
            raise ValueError("Re-review no longer matches materialized train image")
        matching = [source for source in sources
                    if train_image["file_name"].startswith(source["output_prefix"] + "-")]
        if len(matching) != 1:
            raise ValueError("Cannot uniquely map correction to source batch")
        source = matching[0]
        original_name = train_image["file_name"][len(source["output_prefix"]) + 1:]
        original_path = ROOT / source["source_batch_dir"] / "annotations.reviewed.coco.json"
        original = json.loads(original_path.read_text(encoding="utf-8"))
        parent_images = [row for row in original["images"] if row["file_name"] == original_name]
        if len(parent_images) != 1:
            raise ValueError("Corrected image is not uniquely present in original batch")
        parent = parent_images[0]
        if sha256_file(ROOT / source["source_batch_dir"] / "images" / original_name) != sha256_file(
                REVIEW / "images" / item["file_name"]):
            raise ValueError("Re-review and original image bytes differ")
        groups[source["source_batch_dir"]].append({
            "parent_image_id": parent["id"],
            "review_image_id": item["id"],
            "train_image_id": train_id,
        })
    if len(groups) != 2 or sorted(map(len, groups.values())) != [1, 2]:
        raise ValueError(f"Expected two affected train batches, got {dict(groups)}")
    ROUND.mkdir(parents=True)
    before = sum(row["reviewed_annotations"] for row in registry["splits"]["train"]["batches"])
    for source_batch_dir, mappings in sorted(groups.items()):
        parent_dir = ROOT / source_batch_dir
        parent_path = (parent_dir / "annotations.reviewed.coco.json").resolve()
        _verify_review_export(parent_path)
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        fork = ROUND / parent_dir.name
        (fork / "images").mkdir(parents=True)
        for image in parent["images"]:
            shutil.copyfile(parent_dir / "images" / image["file_name"],
                            fork / "images" / image["file_name"])
        for record in registry["splits"]["train"]["batches"]:
            if record["batch_dir"] == source_batch_dir:
                if record.get("provenance_file"):
                    shutil.copyfile(parent_dir / record["provenance_file"],
                                    fork / record["provenance_file"])
                record["batch_dir"] = fork.relative_to(ROOT).as_posix()
                record["reviewed_annotations"] += len(mappings)
                record["reviewed_negatives"] -= len(mappings)
                break
        else:
            raise ValueError("Original batch absent from frozen registry")
        audit_path = fork / "selection-audit.json"
        _write_json_atomic(audit_path, dict(
            purpose="replace old train negatives; no duplicate frames",
            parent_labels_sha256=sha256_file(parent_path),
            correction_labels_sha256=sha256_file(review_path),
            mappings=mappings))
        images, annotations = corrected_batch_contents(parent, review, mappings)
        data = copy.deepcopy(parent)
        data["images"] = images
        data["annotations"] = annotations
        data["info"]["review_overlay"] = dict(
            parent_labels_path=str(parent_path),
            parent_labels_sha256=sha256_file(parent_path),
            correction_labels_path=str(review_path),
            correction_labels_sha256=sha256_file(review_path),
            correction_state_sha256=sha256_file(REVIEW / "review-state.json"),
            mapping_path=str(audit_path.resolve()),
            mapping_sha256=sha256_file(audit_path))
        labels = (fork / "annotations.reviewed.coco.json").resolve()
        _write_json_atomic(labels, data)
        _verify_review_export(labels)
        validate_coco_file(labels, task="ball", require_reviewed=True)
    if held_out != {key: registry["splits"][key] for key in ("valid", "test")}:
        raise ValueError("Held-out split changed")
    after = sum(row["reviewed_annotations"] for row in registry["splits"]["train"]["batches"])
    if after - before != 3:
        raise ValueError("Corrected registry must have exactly three new positives")
    registry_path = ROUND / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    materialized = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid"))
    verified = verify_frozen_dataset(
        DATASET, registry_path=registry_path, project_root=ROOT, task="ball")
    if (materialized["splits"]["train"]["images"] != 1699
            or materialized["splits"]["train"]["annotations"] != 1472):
        raise ValueError("New training data was not a three-label replacement")
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update({
        "dataset_dir": DATASET.relative_to(ROOT).as_posix(),
        "split_registry": registry_path.relative_to(ROOT).as_posix(),
        "output_dir": "models/checkpoints/rfdetr-small-contact-negative-corrections-3-v1",
        "initial_checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "initial_checkpoint_sha256": sha256_file(CHECKPOINT),
        "epochs": 1, "lr": 2e-6, "lr_encoder": 2e-7, "run_test": False,
        "experiment": {
            "name": "contact-negative-corrections-3-v1",
            "hypothesis": "Replacing three missed partly visible balls reduces partial misses without increasing false alarms.",
            "data_policy": "Three human re-review corrections replace old train negatives; 35 confirmed negatives unchanged; no duplicate train images.",
            "evaluation_policy": "Unchanged Chelsea validation first; Watford stays test-only and is not used for tuning.",
            "budget": "One local-GPU epoch; no cloud upload or automatic promotion.",
        },
    })
    _write_json_atomic(CONFIG, config)
    _write_json_atomic(ROUND / "preparation-report.json", dict(
        status="ready_not_trained", corrected_images=3,
        original_train_images=1699, new_train_images=materialized["splits"]["train"]["images"],
        original_annotations=before, corrected_annotations=after,
        review_labels_sha256=sha256_file(review_path),
        review_state_sha256=sha256_file(REVIEW / "review-state.json"),
        registry_sha256=sha256_file(registry_path), verification=verified,
        production_changed=False, test_materialized=False))
    print(f"Prepared 1699 train images with 3 corrected positives; config: {CONFIG}")


if __name__ == "__main__":
    main()
