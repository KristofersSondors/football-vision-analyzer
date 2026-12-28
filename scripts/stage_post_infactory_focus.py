"""Admit the completed focused review and prepare a dashboard training preset."""

import copy
import hashlib
import json
import os
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import (
    _verify_review_export,
    sha256_file,
    verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/post-infactory-focused-34-v2"
ROUND = ROOT / "data/annotations/post-infactory-focused-training-v1"
DATASET = ROOT / "data/processed/football-ball-post-infactory-focused-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-post-infactory-focused-v1.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-infactory-reviewed-160-v1.json"


def main():
    if any(p.exists() for p in (ROUND, DATASET, CONFIG)):
        raise FileExistsError("Preserve existing frozen experiments")
    labels = BATCH / "annotations.reviewed.coco.json"
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task="ball", require_reviewed=True)
    if counts["images"] != 34:
        raise ValueError("Review export does not contain all 34 images")
    data = json.loads(labels.read_text())
    provenance_path = BATCH / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    by_id = {im["id"]: im for im in data["images"]}
    for row in provenance["images"]:
        parent = Path(row["parent_image"]).resolve()
        if not parent.is_relative_to(ROOT) or sha256_file(parent) != row["parent_image_sha256"]:
            raise ValueError("Parent source changed")
        image = by_id[row["image_id"]]
        child = BATCH / "images" / image["file_name"]
        pixels = cv2.imread(str(child))
        if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
            raise ValueError("Invalid reviewed image")
        if row["source_crop_xywh"]:
            left, top, width, height = row["source_crop_xywh"]
            source_pixels = cv2.imread(str(parent))
            ok, encoded = cv2.imencode(
                ".jpg",
                source_pixels[top : top + height, left : left + width],
                [cv2.IMWRITE_JPEG_QUALITY, 98],
            )
            if not ok or hashlib.sha256(encoded.tobytes()).hexdigest() != sha256_file(child):
                raise ValueError("Negative crop does not match its parent and recorded offset")
        elif sha256_file(child) != sha256_file(parent):
            raise ValueError("Reviewed full frame differs from its parent")
    config = json.loads(BASE_CONFIG.read_text())
    registry = json.loads((ROOT / config["split_registry"]).read_text())
    held = copy.deepcopy({k: registry["splits"][k] for k in ("valid", "test")})
    frozen = json.loads((ROOT / config["dataset_dir"] / "dataset-manifest.json").read_text())
    existing_hashes = {im["sha256"] for split in frozen["splits"].values() for im in split["files"]}
    for image in data["images"]:
        if sha256_file(BATCH / "images" / image["file_name"]) in existing_hashes:
            raise ValueError("Reviewed image already present in the frozen dataset")
    records = []
    ROUND.mkdir()
    for source in sorted({im["source_sha256"] for im in data["images"]}):
        assignments = {
            r["source_match_id"]
            for r in registry["splits"]["train"]["batches"]
            if source in (r["source_sha256"], r.get("parent_source_sha256"))
        }
        if len(assignments) != 1 or source in json.dumps(held):
            raise ValueError("Source not exclusively assigned to training")
        match = next(iter(assignments))
        dest = ROUND / ("partition-" + source[:12])
        (dest / "images").mkdir(parents=True)
        partition = copy.deepcopy(data)
        partition["images"] = [im for im in data["images"] if im["source_sha256"] == source]
        ids = {im["id"] for im in partition["images"]}
        partition["annotations"] = [a for a in data["annotations"] if a["image_id"] in ids]
        partition["info"].update(
            source_sha256=source,
            parent_source_sha256=source,
            source_match_id=match,
            training_admitted=True,
            intended_split="train",
            note="Human-approved partition; crop offsets and original parent images remain in the referenced review provenance.",
            review_partition={
                "labels_path": str(labels),
                "labels_sha256": sha256_file(labels),
                "state_sha256": sha256_file(BATCH / "review-state.json"),
            },
        )
        for im in partition["images"]:
            os.link(BATCH / "images" / im["file_name"], dest / "images" / im["file_name"])
        target = dest / "annotations.reviewed.coco.json"
        _write_json_atomic(target, partition)
        _verify_review_export(target)
        summary = validate_coco_file(target, task="ball", require_reviewed=True)
        entry = dict(
            batch_dir=dest.relative_to(ROOT).as_posix(),
            source_sha256=source,
            parent_source_sha256=source,
            source_match_id=match,
            images=summary["images"],
            review_status="reviewed",
            reviewed_annotations=summary["annotations"],
            reviewed_negatives=summary["images"] - summary["annotations"],
        )
        registry["splits"]["train"]["batches"].append(entry)
        records.append(entry)
    assert held == {k: registry["splits"][k] for k in ("valid", "test")}
    registry_path = ROUND / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid")
    )
    verified = verify_frozen_dataset(
        DATASET, registry_path=registry_path, project_root=ROOT, task="ball"
    )
    assert manifest["splits"]["train"]["images"] == 2417
    assert (
        manifest["splits"]["valid"]["output_annotations_sha256"]
        == frozen["splits"]["valid"]["output_annotations_sha256"]
    )
    checkpoint = (
        ROOT / "models/checkpoints/rfdetr-small-infactory-reviewed-160-v1/checkpoint_best_total.pth"
    )
    config.update(
        dataset_dir=DATASET.relative_to(ROOT).as_posix(),
        split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir="models/checkpoints/rfdetr-small-post-infactory-focused-v1",
        initial_checkpoint=checkpoint.relative_to(ROOT).as_posix(),
        initial_checkpoint_sha256=sha256_file(checkpoint),
        epochs=2,
    )
    config["experiment"].update(
        name="post-infactory-focused-v1",
        hypothesis="Approved ball examples and targeted wrong-object crops reduce equipment and sign false detections while preserving recall.",
        data_policy="34 user-reviewed samples added to 2383 images. Two existing training matches; derived negative crops retain parents and offsets. Research-only base data retained.",
        evaluation_policy="Chelsea validation unchanged; compare with initial checkpoint at fixed confidence and on the same external development set. No automatic promotion.",
    )
    _write_json_atomic(CONFIG, config)
    report = dict(
        status="approved_data_ready_for_dashboard_training",
        new_images=34,
        new_ball_boxes=counts["annotations"],
        new_negative_images=34 - counts["annotations"],
        reviewed_labels_sha256=sha256_file(labels),
        review_state_sha256=sha256_file(BATCH / "review-state.json"),
        provenance_sha256=sha256_file(provenance_path),
        approved_partitions=records,
        verification=verified,
        training_started=False,
        splits={
            k: {f: manifest["splits"][k][f] for f in ("images", "annotations", "negative_images")}
            for k in ("train", "valid")
        },
        limitations="Only 34 correlated samples from existing source matches. These include focused background crops, not 34 new independent game moments.",
    )
    _write_json_atomic(ROUND / "preparation-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
