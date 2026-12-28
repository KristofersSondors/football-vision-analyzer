"""Freeze the first 350 user-reviewed France frames into a training-only round.

The live 7,200-frame review stays untouched and may continue independently.
This stages data for a later training run; it does not fit or deploy a model.
"""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import (
    _verify_review_export,
    sha256_file,
    verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-france-2min-full-20260928-pending-v1"
BATCH = ROOT / "data/annotations/ball-france-dense-approved-350-v1"
ROUND = ROOT / "data/annotations/france-dense-350-training-round-v1"
DATASET = ROOT / "data/processed/football-ball-france-dense-350-v1"
PARENT_REGISTRY = ROOT / "data/annotations/assistant-training-round-v1/training-splits.json"
EXPECTED_IDS = set(range(1, 351))


def _reject_existing_source_frames(registry: dict, source_sha: str, frames: set[int]) -> None:
    for record in registry["splits"]["train"]["batches"]:
        if source_sha not in {
            record.get("source_sha256"),
            record.get("parent_source_sha256"),
        }:
            continue
        old = json.loads((ROOT / record["batch_dir"] / "annotations.reviewed.coco.json").read_text())
        overlap = frames & {
            image.get("source_frame_index")
            for image in old["images"]
            if image.get("source_sha256", old["info"].get("source_sha256")) == source_sha
        }
        if overlap:
            raise ValueError(f"Frames already in training: {sorted(overlap)[:10]}")


def main() -> None:
    if any(path.exists() for path in (BATCH, ROUND, DATASET)):
        raise ValueError("Refusing to overwrite an existing reviewed batch, registry, or dataset")

    source_labels = SOURCE / "annotations.coco.json"
    source_drafts = SOURCE / "review-drafts.json"
    source_state = SOURCE / "review-state.json"
    labels_sha = sha256_file(source_labels)
    drafts_sha = sha256_file(source_drafts)
    state_sha = sha256_file(source_state)
    labels = json.loads(source_labels.read_text(encoding="utf-8"))
    drafts = json.loads(source_drafts.read_text(encoding="utf-8"))
    state = json.loads(source_state.read_text(encoding="utf-8"))
    if state["source_annotations_sha256"] != labels_sha:
        raise ValueError("Live review does not match the proposal file")
    if state["machine_drafts_sha256"] != drafts_sha:
        raise ValueError("Live review does not match the AI draft file")
    if not EXPECTED_IDS.issubset({int(value) for value in state["reviews"]}):
        raise ValueError("The first 350 frames have not all been saved")

    selected_images = [item for item in labels["images"] if item["id"] in EXPECTED_IDS]
    if len(selected_images) != 350:
        raise ValueError("Expected exactly 350 distinct source images")
    frames = {item["source_frame_index"] for item in selected_images}
    if frames != set(range(36000, 36350)):
        raise ValueError("Unexpected France source frame range")
    source_sha = labels["info"]["source_sha256"]

    registry = json.loads(PARENT_REGISTRY.read_text(encoding="utf-8"))
    held_out = copy.deepcopy({name: registry["splits"][name] for name in ("valid", "test")})
    if source_sha in json.dumps(held_out):
        raise ValueError("The France source is present in a held-out split")
    _reject_existing_source_frames(registry, source_sha, frames)

    # Prepare a self-contained, checksum-bound subset. Keep original image and
    # proposal IDs so every saved decision retains its exact source reference.
    stage = Path(tempfile.mkdtemp(prefix=".france-dense-350-", dir=BATCH.parent))
    try:
        (stage / "images").mkdir()
        subset = copy.deepcopy(labels)
        subset["images"] = selected_images
        subset["annotations"] = [
            item for item in labels["annotations"] if item["image_id"] in EXPECTED_IDS
        ]
        subset["info"].update(
            parent_review_batch=SOURCE.relative_to(ROOT).as_posix(),
            parent_source_annotations_sha256=labels_sha,
            parent_review_drafts_sha256=drafts_sha,
            parent_review_state_sha256=state_sha,
            partial_review_export="first 350 individually saved decisions",
            training_admitted=False,
        )
        subset_path = stage / "annotations.coco.json"
        _write_json_atomic(subset_path, subset)
        subset_sha = sha256_file(subset_path)

        subset_drafts = copy.deepcopy(drafts)
        subset_drafts["source_annotations_sha256"] = subset_sha
        subset_drafts["drafts"] = {
            key: value for key, value in drafts["drafts"].items() if int(key) in EXPECTED_IDS
        }
        _write_json_atomic(stage / "review-drafts.json", subset_drafts)
        subset_drafts_sha = sha256_file(stage / "review-drafts.json")

        subset_state = copy.deepcopy(state)
        subset_state["source_annotations_sha256"] = subset_sha
        subset_state["machine_drafts_sha256"] = subset_drafts_sha
        subset_state["reviews"] = {
            str(image_id): state["reviews"][str(image_id)]
            for image_id in sorted(EXPECTED_IDS)
        }
        _write_json_atomic(stage / "review-state.json", subset_state)
        for image in selected_images:
            shutil.copy2(SOURCE / "images" / image["file_name"], stage / "images" / image["file_name"])

        store = BallAnnotationReviewStore(stage)
        if store.progress()["reviewed"] != 350 or not store.progress()["can_finalize"]:
            raise ValueError("The frozen subset is not fully reviewed")
        store.finalize()
        reviewed_path = stage / "annotations.reviewed.coco.json"
        _verify_review_export(reviewed_path)
        counts = validate_coco_file(reviewed_path, task="ball", require_reviewed=True)
        if counts["images"] != 350 or counts["annotations"] != 289:
            raise ValueError(f"Saved decisions changed unexpectedly: {counts}")
        _write_json_atomic(
            stage / "partial-review-provenance.json",
            {
                "source_batch": SOURCE.relative_to(ROOT).as_posix(),
                "source_annotations_sha256": labels_sha,
                "source_drafts_sha256": drafts_sha,
                "source_review_state_sha256": state_sha,
                "selected_image_ids": sorted(EXPECTED_IDS),
                "source_frame_range_inclusive": [36000, 36349],
                "counts": counts,
                "human_reviewed": True,
                "selection": "only saved decisions for source images 1 through 350",
            },
        )
        stage.rename(BATCH)
    except Exception:
        # Keep any staging directory for inspection; never modify the live review.
        raise

    registry["splits"]["train"]["batches"].append(
        {
            "batch_dir": BATCH.relative_to(ROOT).as_posix(),
            "source_sha256": source_sha,
            "parent_source_sha256": labels["info"]["parent_source_sha256"],
            "source_match_id": labels["info"]["source_match_id"],
            "images": 350,
            "review_status": "reviewed",
            "reviewer_type": "human",
            "reviewed_annotations": counts["annotations"],
            "reviewed_negatives": 350 - counts["annotations"],
        }
    )
    if held_out != {name: registry["splits"][name] for name in ("valid", "test")}:
        raise ValueError("Validation or test registry changed")
    ROUND.mkdir()
    registry_path = ROUND / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid")
    )
    verification = verify_frozen_dataset(
        DATASET, registry_path=registry_path, project_root=ROOT, task="ball"
    )
    report = {
        "status": "training_data_ready_not_trained",
        "new_images": 350,
        "new_ball_boxes": counts["annotations"],
        "new_negative_images": 350 - counts["annotations"],
        "reviewed_batch": BATCH.relative_to(ROOT).as_posix(),
        "source_review_state_sha256": state_sha,
        "source_review_untouched": True,
        "training_started": False,
        "production_changed": False,
        "test_materialized": False,
        "splits": {
            name: {key: manifest["splits"][name][key] for key in ("images", "annotations", "negative_images")}
            for name in ("train", "valid")
        },
        "verification": verification,
        "limitation": "350 consecutive 60-fps frames are highly correlated and do not constitute 350 independent scenes.",
    }
    _write_json_atomic(ROUND / "preparation-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
