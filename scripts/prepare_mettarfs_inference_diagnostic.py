"""Materialize the new match as an explicitly in-sample inference diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/contact-negative-corrections-3-v1/training-splits.json"
BATCH = ROOT / "data/annotations/mettarfs-pending-review-182-v1"
DEST = ROOT / "outputs/training-experiments/mettarfs-reviewed-194-v1/in-sample-diagnostic"
DATASET = DEST / "dataset"


def main() -> None:
    if DEST.exists() and {item.name for item in DEST.iterdir()} != {"diagnostic-registry.json"}:
        raise FileExistsError("Diagnostic directory already contains completed or foreign files")
    reviewed = BATCH / "annotations.reviewed.coco.json"
    _verify_review_export(reviewed)
    counts = validate_coco_file(reviewed, task="ball", require_reviewed=True)
    if counts["images"] != 179 or counts["annotations"] != 109:
        raise ValueError("Reviewed batch changed")
    info = json.loads(reviewed.read_text(encoding="utf-8"))["info"]
    registry = json.loads(SOURCE.read_text(encoding="utf-8"))
    registry["splits"]["valid"] = {
        "batches": [
            {
                "batch_dir": BATCH.relative_to(ROOT).as_posix(),
                "source_sha256": info["source_sha256"],
                "parent_source_sha256": info["parent_source_sha256"],
                "source_match_id": info["source_match_id"],
                "images": counts["images"],
                "review_status": "reviewed",
                "review_source": "football_vision_ball_review_v1",
                "human_approved": True,
                "reviewed_annotations": counts["annotations"],
                "reviewed_negatives": counts["images"] - counts["annotations"],
            }
        ]
    }
    DEST.mkdir(parents=True, exist_ok=True)
    registry_path = DEST / "diagnostic-registry.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("valid",)
    )
    _write_json_atomic(
        DEST / "README.json",
        {
            "status": "in_sample_diagnostic_only",
            "warning": "This new match is now in candidate training. Never use these metrics as held-out model-selection evidence.",
            "purpose": "Compare incumbent 896 versus 1280 inference on user-reviewed new-video footage.",
            "test_split_materialized": False,
            "images": manifest["splits"]["valid"]["images"],
        },
    )
    print(DATASET)


if __name__ == "__main__":
    main()
