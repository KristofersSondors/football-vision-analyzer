"""Freeze visually screened human reviews as an isolated, train-only experiment.

The original 50-frame review is never modified. Ambiguous boot/background boxes
remain in its review desk but are excluded from this candidate's training data.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import (
    _verify_review_export, sha256_file, verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/diverse-partial-review-50-20260929-v2"
BASE = ROOT / "data/annotations/contact-training-round-v1/training-splits.json"
ROUND = ROOT / "data/annotations/diverse-partial-clean-35-experiment-v1"
DATASET = ROOT / "data/processed/football-ball-diverse-partial-clean-35-experiment-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-diverse-partial-clean-35-experiment-v1.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-contact-v1.json"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"
SELECTED = [*range(1, 16), *range(17, 32), 34, 35, 43, 44, 46]
EXCLUDED = {
    16: "Marked box appears to be a white boot; a separate pink ball is below it.",
    32: "Marked box appears to be a white boot.",
    33: "Blurred white shape cannot be confirmed as the ball.",
    36: "Small France box could be a boot or line detail.",
    37: "Marked box appears to be a player's boot.",
    38: "Marked box appears to be a player's boot.",
    39: "Marked box overlaps the yellow goalkeeper rather than a clear ball.",
    40: "Marked box overlaps a player's body rather than a clear ball.",
    41: "Marked box may be a player's boot.",
    42: "Marked box may be a player's limb or kit detail.",
    45: "Marked box may be the goalkeeper's boot.",
    47: "Marked box overlaps the goalkeeper and is not clearly a ball.",
    48: "Low-light SoccerTrack box is too ambiguous for clean-label training.",
    49: "Low-light SoccerTrack box is too ambiguous for clean-label training.",
    50: "Low-light SoccerTrack box is too ambiguous for clean-label training.",
}


def existing_source_frames(registry: dict, source: str) -> set[int]:
    frames = set()
    for record in registry["splits"]["train"]["batches"]:
        path = ROOT / record["batch_dir"] / "annotations.reviewed.coco.json"
        labels = json.loads(path.read_text(encoding="utf-8"))
        info = labels.get("info", {})
        for item in labels["images"]:
            item_source = item.get("source_sha256", info.get("source_sha256"))
            parent = item.get("parent_source_sha256", info.get("parent_source_sha256"))
            if item_source == source and item.get("source_frame_index") is not None:
                frames.add(int(item["source_frame_index"]))
            if parent == source and item.get("parent_source_frame_index") is not None:
                frames.add(int(item["parent_source_frame_index"]))
    return frames


def main() -> None:
    if any(path.exists() for path in (ROUND, DATASET, CONFIG)):
        raise FileExistsError("Frozen experiment already exists; do not overwrite it")
    labels_path = (SOURCE / "annotations.reviewed.coco.json").resolve()
    _verify_review_export(labels_path)
    counts = validate_coco_file(labels_path, task="ball", require_reviewed=True)
    if counts["images"] != 50 or len(SELECTED) != 35 or set(SELECTED) & set(EXCLUDED):
        raise ValueError("Unexpected review or selection counts")
    original = json.loads(labels_path.read_text(encoding="utf-8"))
    chosen = [item for item in original["images"] if item["id"] in SELECTED]
    if len(chosen) != len(SELECTED) or len(SELECTED) + len(EXCLUDED) != 50:
        raise ValueError("Selection does not partition the review")
    registry = json.loads(BASE.read_text(encoding="utf-8"))
    held_out = copy.deepcopy({key: registry["splits"][key] for key in ("valid", "test")})
    held_text = json.dumps(held_out)
    source_hashes = sorted({item["source_sha256"] for item in chosen})
    if len(source_hashes) != 2 or any(sha in held_text for sha in source_hashes):
        raise ValueError("Unexpected source matches or held-out contamination")
    for source in source_hashes:
        fresh = {int(item["source_frame_index"]) for item in chosen
                 if item["source_sha256"] == source}
        if len(fresh) != sum(item["source_sha256"] == source for item in chosen):
            raise ValueError("Duplicate source frames in new review")
        if fresh & existing_source_frames(registry, source):
            raise ValueError("New review overlaps a prior training source frame")
    ROUND.mkdir()
    audit = {
        "status": "assistant_screened_human_review_subset",
        "original_review": str(labels_path),
        "original_labels_sha256": sha256_file(labels_path),
        "original_review_state_sha256": sha256_file(SOURCE / "review-state.json"),
        "selected_image_ids": SELECTED,
        "excluded_image_ids_and_reasons": EXCLUDED,
        "visual_evidence": "outputs/diverse-partial-review-50-20260929-v2/reviewed-crops and reviewed-context",
        "policy": "Ambiguous labels excluded, not silently converted to negative images or changed in the original review.",
    }
    audit_path = ROUND / "selection-audit.json"
    _write_json_atomic(audit_path, audit)
    for source in source_hashes:
        subset = [item for item in chosen if item["source_sha256"] == source]
        source_info = subset[0]
        batch = ROUND / source_info["source_match_id"]
        (batch / "images").mkdir(parents=True)
        for item in subset:
            shutil.copyfile(SOURCE / "images" / item["file_name"],
                            batch / "images" / item["file_name"])
        data = {
            "info": {
                **original["info"],
                "source_sha256": source,
                "parent_source_sha256": source_info["parent_source_sha256"],
                "source_match_id": source_info["source_match_id"],
                "review_subset": {
                    "labels_path": str(labels_path),
                    "labels_sha256": sha256_file(labels_path),
                    "state_sha256": sha256_file(SOURCE / "review-state.json"),
                    "audit_path": str(audit_path.resolve()),
                    "audit_sha256": sha256_file(audit_path),
                    "selected_image_ids": [item["id"] for item in subset],
                },
            },
            "images": subset,
            "annotations": [item for item in original["annotations"]
                            if item["image_id"] in SELECTED
                            and any(im["id"] == item["image_id"] for im in subset)],
            "categories": original["categories"],
        }
        reviewed = batch / "annotations.reviewed.coco.json"
        _write_json_atomic(reviewed, data)
        _verify_review_export(reviewed.resolve())
        summary = validate_coco_file(reviewed, task="ball", require_reviewed=True)
        registry["splits"]["train"]["batches"].append({
            "batch_dir": batch.relative_to(ROOT).as_posix(),
            "source_sha256": source,
            "parent_source_sha256": source_info["parent_source_sha256"],
            "source_match_id": source_info["source_match_id"],
            "images": summary["images"],
            "review_status": "reviewed",
            "reviewed_annotations": summary["annotations"],
            "reviewed_negatives": summary["images"] - summary["annotations"],
        })
    if held_out != {key: registry["splits"][key] for key in ("valid", "test")}:
        raise ValueError("Held-out splits changed")
    registry_path = ROUND / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid"))
    verification = verify_frozen_dataset(
        DATASET, registry_path=registry_path, project_root=ROOT, task="ball")
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update({
        "dataset_dir": DATASET.relative_to(ROOT).as_posix(),
        "split_registry": registry_path.relative_to(ROOT).as_posix(),
        "output_dir": "models/checkpoints/rfdetr-small-diverse-partial-clean-35-experiment-v1",
        "initial_checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "initial_checkpoint_sha256": sha256_file(CHECKPOINT),
        "epochs": 1, "lr": 2e-6, "lr_encoder": 2e-7, "run_test": False,
        "experiment": {
            "name": "diverse-partial-clean-35-experiment-v1",
            "hypothesis": "Conservatively screened partial-ball examples reduce misses without teaching boots.",
            "data_policy": "35 of 50 user-reviewed frames; 15 ambiguous boxes excluded. Two existing train matches only. No automatic promotion.",
            "evaluation_policy": "Unchanged Chelsea validation, fixed 896 and 0.74; Watford test locked.",
            "budget": "One conservative local-GPU epoch; no cloud compute or uploads.",
        },
    })
    _write_json_atomic(CONFIG, config)
    _write_json_atomic(ROUND / "preparation-report.json", {
        "status": "experimental_training_data_ready_not_trained",
        "selected_new_images": len(SELECTED),
        "excluded_uncertain_images": len(EXCLUDED),
        "source_matches": len(source_hashes),
        "original_labels_sha256": sha256_file(labels_path),
        "selection_audit_sha256": sha256_file(audit_path),
        "train": manifest["splits"]["train"]["images"],
        "valid": manifest["splits"]["valid"]["images"],
        "verification": verification,
        "production_changed": False,
        "test_materialized": False,
    })
    print(json.dumps({"selected": len(SELECTED), "excluded": len(EXCLUDED),
                      "train": manifest["splits"]["train"]["images"],
                      "valid": manifest["splits"]["valid"]["images"],
                      "config": str(CONFIG)}, indent=2))


if __name__ == "__main__":
    main()
