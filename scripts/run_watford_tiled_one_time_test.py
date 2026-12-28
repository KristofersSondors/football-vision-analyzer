"""Run one pre-registered, paired test of full-frame versus tiled ball inference."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/annotations/contact-training-round-v1/training-splits.json"
REVIEW = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"
DATASET = ROOT / "data/processed/football-ball-watford-one-time-tiled-test-v2"
OUTPUT = ROOT / "outputs/training-experiments/watford-one-time-tiled-test-v2"
PLAN = ROOT / "docs/experiments/2026-09-29-watford-tiled-one-time-test.md"
MODES = {
    "full_896": (
        ROOT / "configs/chelsea-trained-ball-validation.json",
        ROOT / "outputs/training-experiments/diverse-partial-clean-35/baseline/report.json",
        "3480df21164c468496f1b5d5d50cf5a85967b4743cd9e880dc4e4f20c9540317",
    ),
    "tiled_896": (
        ROOT / "configs/ball-resolution-probe-tiled-896.json",
        ROOT / "outputs/training-experiments/partial-contact-100/incumbent-tiled-896/report.json",
        "0c18cc039ef6f45da282e9cf4dc329e2a2a97210cb2afc427611005cadcdd278",
    ),
}


def main() -> None:
    if OUTPUT.exists() or DATASET.exists():
        raise FileExistsError("One-time test has already started; never overwrite it")
    labels = (REVIEW / "annotations.reviewed.coco.json").resolve()
    if not labels.is_file():
        raise ValueError("Watford review is incomplete; do not score unreviewed proposals")
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task="ball", require_reviewed=True)
    if counts["images"] != 250:
        raise ValueError("Watford review does not cover all 250 frames")
    if sha256_file(CHECKPOINT) != "0295f9ff5b46ceb49863a5e5ab647667538eb0478c7bafbce1ec0d53a1adaa2a":
        raise ValueError("Incumbent checkpoint changed after pre-registration")
    for _, report, expected_hash in MODES.values():
        if sha256_file(report) != expected_hash:
            raise ValueError("Frozen validation choice changed after pre-registration")
    plan_hash = sha256_file(PLAN)
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    test_record = registry["splits"]["test"]["batches"][0]
    test_record.update({
        "batch_dir": REVIEW.relative_to(ROOT).as_posix(),
        "images": counts["images"],
        "review_status": "reviewed",
        "reviewed_annotations": counts["annotations"],
        "reviewed_negatives": counts["images"] - counts["annotations"],
    })
    OUTPUT.mkdir(parents=True)
    registry_path = OUTPUT / "frozen-test-registry.json"
    _write_json_atomic(registry_path, registry)
    registry_hash = sha256_file(registry_path)
    state = {
        "status": "running",
        "phase": "materialize_test_once",
        "started_at": datetime.now(UTC).isoformat(),
        "plan_sha256": plan_hash,
        "split_registry_sha256": registry_hash,
        "reviewed_labels_sha256": sha256_file(labels),
        "review_state_sha256": sha256_file(REVIEW / "review-state.json"),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "threshold": 0.74,
        "production_changed": False,
    }

    def save() -> None:
        _write_json_atomic(OUTPUT / "status.json", state)

    try:
        save()
        materialize_reviewed_ball_dataset(registry_path, DATASET, project_root=ROOT, splits=("test",))
        integrity = verify_frozen_dataset(DATASET, registry_path=registry_path,
                                          project_root=ROOT, task="ball", splits=("test",))
        _write_json_atomic(OUTPUT / "dataset-integrity.json", integrity)
        for name, (config, validation, _) in MODES.items():
            state["phase"] = name
            save()
            command = [
                sys.executable, "-u", "scripts/evaluate_ball_detector.py",
                "--config", str(config), "--dataset-dir", str(DATASET),
                "--output-dir", str(OUTPUT / name),
                "--checkpoint", str(CHECKPOINT), "--resolution", "896",
                "--thresholds", "0.74", "--iou-threshold", "0.5",
                "--split", "test", "--allow-test",
                "--validation-report", str(validation),
            ]
            with (OUTPUT / f"{name}.log").open("w", encoding="utf-8") as handle:
                subprocess.run(command, cwd=ROOT, stdout=handle,
                               stderr=subprocess.STDOUT, check=True)
        full = json.loads((OUTPUT / "full_896/report.json").read_text(encoding="utf-8"))
        tiled = json.loads((OUTPUT / "tiled_896/report.json").read_text(encoding="utf-8"))
        if (full["annotation_sha256"] != tiled["annotation_sha256"]
                or full["model"]["checkpoint_sha256"] != tiled["model"]["checkpoint_sha256"]
                or full["best_threshold"] != 0.74
                or tiled["best_threshold"] != 0.74):
            raise ValueError("Paired test runs differ in labels, checkpoint or threshold")
        a, b = full["best"], tiled["best"]
        partial_a = a["recall_by_ball_visibility"]["visible_partial"]
        partial_b = b["recall_by_ball_visibility"]["visible_partial"]
        gate = (b["f1"] > a["f1"]
                and partial_b["true_positives"] >= partial_a["true_positives"]
                and b["false_positives"] - a["false_positives"] <= 2)
        _write_json_atomic(OUTPUT / "comparison.json", {
            "status": "completed_one_time_test",
            "plan_sha256": plan_hash,
            "same_checkpoint_sha256": sha256_file(CHECKPOINT),
            "test_annotations_sha256": full["annotation_sha256"],
            "test_images": full["dataset"]["images"],
            "fixed_confidence_threshold": 0.74,
            "full_896": a,
            "tiled_896": b,
            "delta": {key: b[key] - a[key] for key in
                      ("true_positives", "false_positives", "false_negatives", "f1")},
            "passes_preregistered_gate": gate,
            "production_changed": False,
            "limitations": "Watford had been used for engineering previews before this labeled one-time test; 250 sampled images do not measure full-match false positives or runtime.",
        })
        state.update(status="completed", phase="comparison_complete",
                     completed_at=datetime.now(UTC).isoformat())
    except BaseException as exc:
        state.update(status="failed", error=str(exc), failed_at=datetime.now(UTC).isoformat())
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
