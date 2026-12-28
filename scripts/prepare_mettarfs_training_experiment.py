"""Add the new video's assistant-screened balls to a train-only experiment."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REGISTRY = ROOT / "data/annotations/contact-negative-corrections-3-v1/training-splits.json"
BATCH = ROOT / "data/annotations/mettarfs-assistant-clear-ball-v1"
DEST = ROOT / "data/annotations/mettarfs-assistant-118-experiment-v1"
DATASET = ROOT / "data/processed/football-ball-mettarfs-assistant-118-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-mettarfs-assistant-118-v1.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-contact-negative-corrections-3-v1.json"


def main() -> None:
    if DEST.exists() or DATASET.exists() or CONFIG.exists():
        raise FileExistsError("Experiment already exists; refusing to overwrite")
    reviewed = BATCH / "annotations.reviewed.coco.json"
    _verify_review_export(reviewed)
    counts = validate_coco_file(reviewed, task="ball", require_reviewed=True)
    if counts["images"] != 118 or counts["annotations"] != 118:
        raise ValueError(f"Unexpected reviewed source count: {counts}")
    data = json.loads(reviewed.read_text(encoding="utf-8"))
    info = data["info"]
    registry = json.loads(SOURCE_REGISTRY.read_text(encoding="utf-8"))
    held_before = json.dumps([registry["splits"][name] for name in ("valid", "test")], sort_keys=True)
    source_hash = info["parent_source_sha256"]
    if source_hash in held_before or info["source_match_id"] in held_before:
        raise ValueError("New source overlaps held-out data")
    if source_hash in json.dumps(registry["splits"]["train"]):
        raise ValueError("New source already exists in train")
    registry["splits"]["train"]["batches"].append(dict(
        batch_dir=BATCH.relative_to(ROOT).as_posix(),
        source_sha256=info["source_sha256"],
        parent_source_sha256=info["parent_source_sha256"],
        source_match_id=info["source_match_id"], images=counts["images"],
        review_status="reviewed", review_source="assistant_visual_contact_sheet_v1",
        human_approved=False, reviewed_annotations=counts["annotations"],
        reviewed_negatives=0))
    if held_before != json.dumps([registry["splits"][name] for name in ("valid", "test")], sort_keys=True):
        raise AssertionError("Held-out splits changed")
    DEST.mkdir(parents=True)
    registry_path = DEST / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(registry_path, DATASET,
                                                  project_root=ROOT, splits=("train", "valid"))
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(dataset_dir=DATASET.relative_to(ROOT).as_posix(),
                  split_registry=registry_path.relative_to(ROOT).as_posix(),
                  output_dir="models/checkpoints/rfdetr-small-mettarfs-assistant-118-v1",
                  initial_checkpoint="models/checkpoints/rfdetr-small-football-ball-v3-dev-896/checkpoint_final_epoch_9.pth",
                  initial_checkpoint_sha256=sha256_file(ROOT / "models/checkpoints/rfdetr-small-football-ball-v3-dev-896/checkpoint_final_epoch_9.pth"),
                  epochs=2, run_test=False)
    config["experiment"] = dict(
        name="mettarfs-assistant-118-v1",
        hypothesis="Clear ball samples from a genuinely new, edited source improve domain coverage without worsening Chelsea validation.",
        data_policy="118 assistant-screened high-confidence visible balls from the user-provided source, with obvious boot/sign/person false matches excluded. Not human-approved. The rest of 300 samples remain review-only. Treat the full edited source as one train-only group.",
        evaluation_policy="Compare to the frozen incumbent on unchanged Chelsea validation at confidence 0.74, IoU 0.5; never access locked test or auto-promote.",
        budget="Two epochs on local RTX 4060; no cloud upload.")
    _write_json_atomic(CONFIG, config)
    _write_json_atomic(DEST / "preparation-report.json", dict(
        source_video=info["source_video"], source_sha256=source_hash,
        assistant_screened_images=counts["images"], human_approved=False,
        labels_sha256=sha256_file(reviewed), valid_unchanged=True,
        test_not_materialized=True, training_started=False,
        splits={name: {key: manifest["splits"][name][key] for key in
                       ("images", "annotations", "negative_images")}
                for name in manifest["materialized_splits"]},
        caveat="Assistant visual audit is lower confidence than user-confirmed review; candidate checkpoint must beat unchanged validation before use."))
    print(json.dumps(dict(registry=str(registry_path), config=str(CONFIG),
                          new_train_images=counts["images"],
                          train_images=manifest["splits"]["train"]["images"],
                          valid_images=manifest["splits"]["valid"]["images"]), indent=2))


if __name__ == "__main__":
    main()
