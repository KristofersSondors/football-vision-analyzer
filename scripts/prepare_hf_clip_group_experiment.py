"""Prepare an external-label candidate with whole-clip holdout and no test leakage."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/hf-martinjolif-football-ball-detection/data"
AUDIT = ROOT / "outputs/external-dataset-audits/hf-martinjolif-football-ball-detection/audit.json"
BASE_REGISTRY = ROOT / "data/annotations/mettarfs-reviewed-194-v1/training-splits.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-mettarfs-reviewed-194-v1.json"
DEST = ROOT / "data/annotations/hf-martinjolif-clip-group-v1"
TRAIN_DATASET = ROOT / "data/processed/football-ball-hf-clip-group-v1"
EXTERNAL_EVAL = ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset"
CONFIG = ROOT / "configs/training/rfdetr-small-hf-clip-group-v1.json"
CHECKPOINTS = ROOT / "models/checkpoints/rfdetr-small-hf-clip-group-v1"
HOLDOUT_CLIPS = {"0a2d9b", "42ba34", "c01561"}
REVISION = "1341bc97314029853764141e6f9fffca1fed8bd8"
PATTERN = re.compile(r"^(?P<clip>[a-z0-9]+)_0_mp4-(?P<frame>\d+)_jpg\.rf\.[a-f0-9]+$")


def _inventory() -> dict[str, list[tuple[int, Path, Path]]]:
    clips = defaultdict(list)
    for vendor_split in ("train", "valid", "test"):
        for image_path in sorted((SOURCE / vendor_split / "images").glob("*.jpg")):
            match = PATTERN.match(image_path.stem)
            if match is None:
                raise ValueError(f"Unexpected external image name: {image_path.name}")
            label_path = SOURCE / vendor_split / "labels" / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise ValueError(f"Missing external label: {label_path}")
            clips[match["clip"]].append((int(match["frame"]), image_path, label_path))
    if len(clips) != 14 or sum(map(len, clips.values())) != 1237:
        raise ValueError("External dataset inventory changed")
    for clip, records in clips.items():
        records.sort(key=lambda item: item[0])
        if len({item[0] for item in records}) != len(records):
            raise ValueError(f"Clip {clip} repeats source frame indices")
    return dict(clips)


def _source_hash(records: list[tuple[int, Path, Path]]) -> str:
    digest = hashlib.sha256()
    digest.update(REVISION.encode())
    for frame, image_path, label_path in records:
        digest.update(f"{frame}:{image_path.name}:".encode())
        digest.update(sha256_file(image_path).encode())
        digest.update(label_path.read_bytes())
    return digest.hexdigest()


def _selected(records: list[tuple[int, Path, Path]], *, holdout: bool):
    if holdout:
        return records
    count = 30
    indices = {round(number * (len(records) - 1) / (count - 1)) for number in range(count)}
    if len(indices) != count:
        raise ValueError("Spaced selection unexpectedly duplicated frames")
    return [records[index] for index in sorted(indices)]


def _make_batch(clip: str, records: list[tuple[int, Path, Path]], audit_sha: str) -> dict:
    holdout = clip in HOLDOUT_CLIPS
    source_hash = _source_hash(records)
    batch_dir = DEST / clip
    image_dir = batch_dir / "images"
    image_dir.mkdir(parents=True)
    images, annotations = [], []
    for frame, source_image, label_path in _selected(records, holdout=holdout):
        pixels = cv2.imread(str(source_image))
        if pixels is None:
            raise ValueError(f"Cannot read {source_image}")
        height, width = pixels.shape[:2]
        values = label_path.read_text(encoding="utf-8").split()
        if len(values) != 5 or values[0] != "0":
            raise ValueError(f"Expected one published ball box in {label_path}")
        cx, cy, box_w, box_h = map(float, values[1:])
        x1 = max(0.0, (cx - box_w / 2) * width)
        y1 = max(0.0, (cy - box_h / 2) * height)
        x2 = min(float(width), (cx + box_w / 2) * width)
        y2 = min(float(height), (cy + box_h / 2) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid published box in {label_path}")
        image_id = len(images) + 1
        images.append(
            {
                "id": image_id,
                "file_name": source_image.name,
                "width": width,
                "height": height,
                "source_frame_index": frame,
                "ball_visibility": "visible_unspecified",
                "review_status": "reviewed",
                "review_source": "external_published_yolo_label_sample_audited",
                "published_label_unverified_individually": True,
            }
        )
        bbox = [x1, y1, x2 - x1, y2 - y1]
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            }
        )
        os.link(source_image, image_dir / source_image.name)
    info = {
        "annotation_task": "ball",
        "annotation_status": "reviewed",
        "review_tool": "published_external_labels_with_sample_visual_audit_v1",
        "source_dataset": "martinjolif/football-ball-detection",
        "source_revision": REVISION,
        "source_video": f"hf://datasets/martinjolif/football-ball-detection/{clip}",
        "source_sha256": source_hash,
        "parent_source_sha256": source_hash,
        "source_match_id": f"hf-martinjolif-clip-{clip}",
        "declared_license": "CC BY 4.0",
        "human_approved": False,
        "individual_labels_locally_verified": False,
        "training_admitted": False,
        "note": "Published third-party boxes, format checked and 98-image cross-clip sample visually inspected. Candidate-only; do not conflate with user-confirmed labels.",
    }
    reviewed = {
        "info": info,
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "ball"}],
    }
    reviewed_path = batch_dir / "annotations.reviewed.coco.json"
    _write_json_atomic(reviewed_path, reviewed)
    counts = validate_coco_file(reviewed_path, task="ball", require_reviewed=True)
    provenance = {
        "source_sha256": source_hash,
        "parent_source_sha256": source_hash,
        "source_match_id": info["source_match_id"],
        "source_dataset": info["source_dataset"],
        "source_revision": REVISION,
        "declared_license": info["declared_license"],
        "sample_audit_sha256": audit_sha,
        "published_labels_individually_verified": False,
        "source_clip_total_frames": len(records),
        "selected_images": counts["images"],
        "split_intent": "external_holdout" if holdout else "train_candidate",
    }
    provenance_path = batch_dir / "external-provenance.json"
    _write_json_atomic(provenance_path, provenance)
    return {
        "batch_dir": batch_dir.relative_to(ROOT).as_posix(),
        "source_sha256": source_hash,
        "parent_source_sha256": source_hash,
        "source_match_id": info["source_match_id"],
        "provenance_file": provenance_path.name,
        "provenance_sha256": sha256_file(provenance_path),
        "images": counts["images"],
        "review_status": "reviewed",
        "review_source": "external_published_yolo_label_sample_audited",
        "human_approved": False,
        "reviewed_annotations": counts["annotations"],
        "reviewed_negatives": 0,
    }


def main() -> None:
    for target in (DEST, TRAIN_DATASET, EXTERNAL_EVAL, CONFIG, CHECKPOINTS):
        if target.exists():
            raise FileExistsError(f"Experiment already exists; refusing overwrite: {target}")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if audit["pinned_revision"] != REVISION or audit["errors"] or audit["images"] != 1237:
        raise ValueError("External dataset audit failed")
    if not (AUDIT.parent / "sample-audit.json").is_file():
        raise ValueError("Visual sample audit missing")
    clips = _inventory()
    if set(HOLDOUT_CLIPS) - set(clips):
        raise ValueError("Configured holdout clip missing")

    audit_sha = sha256_file(AUDIT)
    DEST.mkdir(parents=True)
    train_records, holdout_records = [], []
    for clip, records in sorted(clips.items()):
        record = _make_batch(clip, records, audit_sha)
        (holdout_records if clip in HOLDOUT_CLIPS else train_records).append(record)
    registry = json.loads(BASE_REGISTRY.read_text(encoding="utf-8"))
    original_valid = json.dumps(registry["splits"]["valid"], sort_keys=True)
    original_test = json.dumps(registry["splits"]["test"], sort_keys=True)
    registry["splits"]["train"]["batches"].extend(train_records)
    train_registry_path = DEST / "training-splits.json"
    _write_json_atomic(train_registry_path, registry)
    train_manifest = materialize_reviewed_ball_dataset(
        train_registry_path, TRAIN_DATASET, project_root=ROOT, splits=("train", "valid")
    )
    if (
        json.dumps(registry["splits"]["valid"], sort_keys=True) != original_valid
        or json.dumps(registry["splits"]["test"], sort_keys=True) != original_test
    ):
        raise AssertionError("Project held-out splits changed")
    external_registry = json.loads(BASE_REGISTRY.read_text(encoding="utf-8"))
    external_registry["splits"]["valid"] = {"batches": holdout_records}
    external_registry_path = DEST / "external-holdout-splits.json"
    _write_json_atomic(external_registry_path, external_registry)
    external_manifest = materialize_reviewed_ball_dataset(
        external_registry_path, EXTERNAL_EVAL, project_root=ROOT, splits=("valid",)
    )

    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(
        dataset_dir=TRAIN_DATASET.relative_to(ROOT).as_posix(),
        split_registry=train_registry_path.relative_to(ROOT).as_posix(),
        output_dir=CHECKPOINTS.relative_to(ROOT).as_posix(),
        epochs=2,
        run_test=False,
    )
    config["experiment"] = {
        "name": "hf-clip-group-v1",
        "hypothesis": "Whole-clip-diverse, published ball labels improve unseen broadcast camera recall without regressing Chelsea or Metta/RFS.",
        "data_policy": "11 external source clips, 30 spaced positive frames each. Third-party annotations are format-checked and sample-audited, not individually verified. Three entirely separate source clips are external development holdout. Existing Metta/RFS reviewed images remain train-only.",
        "evaluation_policy": "Chelsea 140-image project validation remains byte-for-byte unchanged. Evaluate three source-group-held-out external clips separately; no original Watford final test, no auto-promotion.",
        "budget": "Two CUDA epochs on local RTX 4060; no cloud charge.",
    }
    _write_json_atomic(CONFIG, config)
    report = {
        "external_train_clips": sorted(set(clips) - HOLDOUT_CLIPS),
        "external_holdout_clips": sorted(HOLDOUT_CLIPS),
        "external_train_images": 330,
        "external_holdout_images": external_manifest["splits"]["valid"]["images"],
        "total_train_images": train_manifest["splits"]["train"]["images"],
        "chelsea_valid_images": train_manifest["splits"]["valid"]["images"],
        "chelsea_annotations_sha256": train_manifest["splits"]["valid"][
            "output_annotations_sha256"
        ],
        "original_test_not_materialized": True,
        "original_valid_unchanged": True,
        "training_started": False,
        "published_labels_individually_verified": False,
    }
    _write_json_atomic(DEST / "preparation-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
