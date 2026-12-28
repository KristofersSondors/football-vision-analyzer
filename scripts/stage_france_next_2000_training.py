"""Freeze three completed France review batches into a local training round.

Adds exactly 2,000 reviewed consecutive frames to train only. Validation and
locked test are copied unchanged; the currently deployed model is untouched.
"""

from __future__ import annotations

import copy
import json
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
BASE = ROOT / "data/annotations/france-dense-350-training-round-v1/training-splits.json"
ROUND = ROOT / "data/annotations/france-next-2000-training-round-v1"
DATASET = ROOT / "data/processed/football-ball-france-next-2000-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-france-next-2000-v1.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-keeper-v3.json"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"
BATCHES = (
    ("ball-france-next-858-1357-assistant-20260928-v1", 500, 36857, 37356),
    ("ball-france-next-1358-1857-assistant-20260928-v2", 500, 37357, 37856),
    ("ball-france-next-1858-2857-assistant-20260928-v1", 1000, 37857, 38856),
)


def main() -> None:
    if any(path.exists() for path in (ROUND, DATASET, CONFIG)):
        raise FileExistsError("Never overwrite a frozen training round, dataset, or config")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    registry = json.loads(BASE.read_text(encoding="utf-8"))
    held_out = copy.deepcopy({name: registry["splits"][name] for name in ("valid", "test")})
    existing_frames = set()
    for record in registry["splits"]["train"]["batches"]:
        if record["source_match_id"] != "france-v-united-states-2019-wwc":
            continue
        data = json.loads((ROOT / record["batch_dir"] / "annotations.reviewed.coco.json").read_text())
        existing_frames.update(
            int(image["source_frame_index"])
            for image in data["images"]
            if image.get("source_frame_index") is not None
        )

    admitted = set()
    summaries = []
    for name, expected_count, first, last in BATCHES:
        batch = ROOT / "data/annotations" / name
        store = BallAnnotationReviewStore(batch)
        progress = store.progress()
        if progress["reviewed"] != expected_count or not progress["can_finalize"]:
            raise ValueError(f"Review incomplete: {name}: {progress}")
        labels = batch / "annotations.reviewed.coco.json"
        _verify_review_export(labels)
        counts = validate_coco_file(labels, task="ball", require_reviewed=True)
        data = json.loads(labels.read_text(encoding="utf-8"))
        frames = {int(image["source_frame_index"]) for image in data["images"]}
        if counts["images"] != expected_count or frames != set(range(first, last + 1)):
            raise ValueError(f"Unexpected frame coverage in {name}")
        if frames & existing_frames or frames & admitted:
            raise ValueError(f"Training frame duplication in {name}")
        info = data["info"]
        if (info["source_match_id"] != "france-v-united-states-2019-wwc"
                or info["source_sha256"] in json.dumps(held_out)):
            raise ValueError(f"Held-out match/source contamination in {name}")
        admitted.update(frames)
        record = {
            "batch_dir": batch.relative_to(ROOT).as_posix(),
            "source_sha256": info["source_sha256"],
            "parent_source_sha256": info["parent_source_sha256"],
            "source_match_id": info["source_match_id"],
            "images": counts["images"],
            "review_status": "reviewed",
            "reviewer_type": "human",
            "reviewed_annotations": counts["annotations"],
            "reviewed_negatives": counts["images"] - counts["annotations"],
        }
        registry["splits"]["train"]["batches"].append(record)
        summaries.append({
            **record,
            "reviewed_labels_sha256": sha256_file(labels),
            "review_state_sha256": sha256_file(batch / "review-state.json"),
            "source_frame_range_inclusive": [first, last],
        })

    if len(admitted) != 2000 or held_out != {name: registry["splits"][name] for name in ("valid", "test")}:
        raise ValueError("Unexpected training/held-out split change")

    ROUND.mkdir()
    registry_path = ROUND / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid")
    )
    verification = verify_frozen_dataset(
        DATASET, registry_path=registry_path, project_root=ROOT, task="ball"
    )

    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update({
        "dataset_dir": DATASET.relative_to(ROOT).as_posix(),
        "split_registry": registry_path.relative_to(ROOT).as_posix(),
        "output_dir": "models/checkpoints/rfdetr-small-france-next-2000-v1",
        "initial_checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "initial_checkpoint_sha256": sha256_file(CHECKPOINT),
        "epochs": 1,
        "lr": 2e-6,
        "lr_encoder": 2e-7,
        "run_test": False,
    })
    config["experiment"] = {
        "name": "france-reviewed-next-2000-v1",
        "hypothesis": "Reviewed throw-in, flight, and left-flank examples improve partial-ball recall without adding boot/board false detections.",
        "data_policy": "Add exactly 2,000 saved and finalized France frames to train. They are highly correlated consecutive frames, not 2,000 independent scenes. Preserve the existing diverse train batches and unchanged Chelsea validation; Watford test remains locked.",
        "evaluation_policy": "Separate candidate; compare with the existing contact-v1 baseline on fixed Chelsea validation at 0.74 confidence, IoU 0.5. No automatic production promotion or locked-test access.",
        "budget": "One local GPU epoch, conservative learning rate, no cloud compute or uploads.",
    }
    _write_json_atomic(CONFIG, config)
    report = {
        "status": "training_data_ready_not_trained",
        "new_images": 2000,
        "new_ball_boxes": sum(item["reviewed_annotations"] for item in summaries),
        "new_negative_images": sum(item["reviewed_negatives"] for item in summaries),
        "batches": summaries,
        "test_materialized": False,
        "production_changed": False,
        "config": CONFIG.relative_to(ROOT).as_posix(),
        "splits": {
            name: {
                key: manifest["splits"][name][key]
                for key in ("images", "annotations", "negative_images")
            }
            for name in ("train", "valid")
        },
        "verification": verification,
        "limitation": "One match contributes many adjacent frames; validation on another match is essential before promoting this candidate.",
    }
    _write_json_atomic(ROUND / "preparation-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
