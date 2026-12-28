"""Stage corrected amateur contact labels as an isolated, train-only experiment."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import (
    _verify_review_export, sha256_file, verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/annotations/contact-training-round-v1/training-splits.json"
BATCH = ROOT / "data/annotations/partial-ball-review-100-20260929-v2"
AUDIT = ROOT / "outputs/partial-ball-review-100-20260929-v2/quality-gate.json"
ROUND = ROOT / "data/annotations/partial-contact-100-experiment-v1"
DATASET = ROOT / "data/processed/football-ball-partial-contact-100-experiment-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-partial-contact-100-experiment-v1.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-contact-v1.json"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"


def existing_amateur_frames(registry: dict, source_sha: str) -> set[int]:
    frames: set[int] = set()
    for record in registry["splits"]["train"]["batches"]:
        batch = ROOT / record["batch_dir"]
        path = batch / "annotations.reviewed.coco.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        info = data.get("info", {})
        for image in data.get("images", []):
            source = image.get("source_sha256", info.get("source_sha256"))
            parent = image.get("parent_source_sha256", info.get("parent_source_sha256"))
            if source == source_sha and image.get("source_frame_index") is not None:
                frames.add(int(image["source_frame_index"]))
            elif parent == source_sha and image.get("parent_source_frame_index") is not None:
                frames.add(int(image["parent_source_frame_index"]))
    return frames


def main() -> None:
    resume_verified_files = (ROUND.is_dir() and DATASET.is_dir() and not CONFIG.exists()
                             and (ROUND / "training-splits.json").is_file()
                             and (DATASET / "dataset-manifest.json").is_file())
    if not resume_verified_files and any(path.exists() for path in (ROUND, DATASET, CONFIG)):
        raise FileExistsError("Never overwrite a frozen experiment")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    labels = BATCH / "annotations.reviewed.coco.json"
    if (audit["status"] != "experimental_train_candidate_with_weak_label_warnings"
            or audit["reviewed_labels_sha256"] != sha256_file(labels)):
        raise ValueError("The corrected review must pass the quality gate first")
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task="ball", require_reviewed=True)
    if counts["images"] != 100 or counts["annotations"] != 100:
        raise ValueError(f"Unexpected review counts: {counts}")
    data = json.loads(labels.read_text(encoding="utf-8"))
    info = data["info"]
    registry = json.loads(BASE.read_text(encoding="utf-8"))
    held_out = copy.deepcopy({split: registry["splits"][split] for split in ("valid", "test")})
    source_sha = info["source_sha256"]
    if (info["source_match_id"] != "afa-olaine-v-fs-metta"
            or source_sha in json.dumps(held_out)):
        raise ValueError("Held-out match/source contamination")
    new_frames = {int(image["source_frame_index"]) for image in data["images"]}
    if len(new_frames) != 100 or new_frames & existing_amateur_frames(registry, source_sha):
        raise ValueError("Duplicate source frame in the existing training pool")
    record = dict(
        batch_dir=BATCH.relative_to(ROOT).as_posix(),
        source_sha256=source_sha,
        parent_source_sha256=info["parent_source_sha256"],
        source_match_id=info["source_match_id"],
        images=counts["images"], review_status="reviewed",
        reviewed_annotations=counts["annotations"], reviewed_negatives=0,
    )
    registry["splits"]["train"]["batches"].append(record)
    if held_out != {split: registry["splits"][split] for split in ("valid", "test")}:
        raise ValueError("Held-out splits changed")
    registry_path = ROUND / "training-splits.json"
    if resume_verified_files:
        if json.loads(registry_path.read_text(encoding="utf-8")) != registry:
            raise ValueError("Existing staged registry differs from current corrected review")
        manifest = json.loads((DATASET / "dataset-manifest.json").read_text(encoding="utf-8"))
    else:
        ROUND.mkdir()
        _write_json_atomic(registry_path, registry)
        manifest = materialize_reviewed_ball_dataset(
            registry_path, DATASET, project_root=ROOT, splits=("train", "valid")
        )
    verification = verify_frozen_dataset(
        DATASET, registry_path=registry_path, project_root=ROOT, task="ball"
    )
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(dict(
        dataset_dir=DATASET.relative_to(ROOT).as_posix(),
        split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir="models/checkpoints/rfdetr-small-partial-contact-100-experiment-v1",
        initial_checkpoint=CHECKPOINT.relative_to(ROOT).as_posix(),
        initial_checkpoint_sha256=sha256_file(CHECKPOINT),
        epochs=1, lr=2e-6, lr_encoder=2e-7, run_test=False,
    ))
    config["experiment"] = dict(
        name="partial-contact-100-experiment-v1",
        hypothesis="Corrected amateur contact frames improve partial-ball recall without adding false detections.",
        data_policy="100 frames from 20 near-adjacent moments, mostly accepted propagated boxes. Critical observed misplacements corrected; weak-label warnings retained. Train only; no automatic model promotion.",
        evaluation_policy="Use unchanged Chelsea validation at fixed operating point against incumbent contact-v1. Keep Watford test locked. Reject on regression.",
        budget="One conservative local-GPU epoch; no cloud compute or uploads.",
    )
    _write_json_atomic(CONFIG, config)
    _write_json_atomic(ROUND / "preparation-report.json", dict(
        status="experimental_training_data_ready_not_trained",
        new_images=100, new_ball_boxes=100, new_source_moments=20,
        reviewed_labels_sha256=sha256_file(labels), quality_audit_sha256=sha256_file(AUDIT),
        source_review_state_sha256=sha256_file(BATCH / "review-state.json"),
        training_admitted_to_candidate=True, production_changed=False,
        test_materialized=False,
        splits={name: {key: manifest["splits"][name][key] for key in
                       ("images", "annotations", "negative_images")}
                for name in ("train", "valid")},
        verification=verification,
        limitation="Most boxes are propagated drafts; 100 frames represent only 20 moments. Candidate must beat the incumbent on held-out validation before any promotion.",
    ))
    print(json.dumps(dict(status="ready", train=manifest["splits"]["train"]["images"],
                          valid=manifest["splits"]["valid"]["images"], config=str(CONFIG)), indent=2))


if __name__ == "__main__":
    main()
