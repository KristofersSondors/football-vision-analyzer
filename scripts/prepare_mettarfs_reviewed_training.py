"""Build a train-only candidate from human-reviewed and visually audited frames."""

from __future__ import annotations

import json
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BASE_REGISTRY = ROOT / "data/annotations/contact-negative-corrections-3-v1/training-splits.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-contact-negative-corrections-3-v1.json"
INCUMBENT = (
    ROOT / "models/checkpoints/rfdetr-small-football-ball-v3-dev-896/checkpoint_final_epoch_9.pth"
)
REVIEWED = ROOT / "data/annotations/mettarfs-pending-review-182-v1"
MINED = ROOT / "data/annotations/mettarfs-hard-mining-22-v1"
DEST = ROOT / "data/annotations/mettarfs-reviewed-194-v1"
DATASET = ROOT / "data/processed/football-ball-mettarfs-reviewed-194-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-mettarfs-reviewed-194-v1.json"
CHECKPOINTS = ROOT / "models/checkpoints/rfdetr-small-mettarfs-reviewed-194-v1"


def _load_batch(
    batch: Path, *, expected_images: int, expected_annotations: int
) -> tuple[dict, dict]:
    path = batch / "annotations.reviewed.coco.json"
    _verify_review_export(path)
    counts = validate_coco_file(path, task="ball", require_reviewed=True)
    if (counts["images"], counts["annotations"]) != (expected_images, expected_annotations):
        raise ValueError(f"Unexpected reviewed count in {batch.name}: {counts}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, counts


def main() -> None:
    for target in (DEST, DATASET, CONFIG, CHECKPOINTS):
        if target.exists():
            raise FileExistsError(f"Experiment already exists; refusing to overwrite {target}")

    human, human_counts = _load_batch(REVIEWED, expected_images=179, expected_annotations=109)
    mined, mined_counts = _load_batch(MINED, expected_images=15, expected_annotations=11)
    if human["info"]["source_sha256"] != mined["info"]["source_sha256"]:
        raise ValueError("The two batches have different video sources")
    if human["info"]["source_match_id"] != mined["info"]["source_match_id"]:
        raise ValueError("The two batches have different match identities")
    human_frames = {item["source_frame_index"] for item in human["images"]}
    mined_frames = {item["source_frame_index"] for item in mined["images"]}
    if overlap := human_frames & mined_frames:
        raise ValueError(f"Mined frames overlap human review: {sorted(overlap)}")

    audit_path = MINED / "visual-audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["reviewed_annotations_sha256"] != sha256_file(
        MINED / "annotations.reviewed.coco.json"
    ):
        raise ValueError("Visual audit no longer matches the mined labels")
    if len(audit["checked_images"]) != 15 or len(audit["excluded_ambiguous_image_ids"]) != 7:
        raise ValueError("Unexpected visual audit inventory")
    for item in audit["checked_images"]:
        image = next(image for image in mined["images"] if image["id"] == item["image_id"])
        if sha256_file(MINED / "images" / image["file_name"]) != item["image_sha256"]:
            raise ValueError(f"Audited image changed: {image['file_name']}")

    registry = json.loads(BASE_REGISTRY.read_text(encoding="utf-8"))
    held_before = json.dumps(
        [registry["splits"][name] for name in ("valid", "test")], sort_keys=True
    )
    source_sha = human["info"]["source_sha256"]
    match_id = human["info"]["source_match_id"]
    if source_sha in held_before or match_id in held_before:
        raise ValueError("New video overlaps held-out data")
    if source_sha in json.dumps(registry["splits"]["train"]):
        raise ValueError("New video already exists in the baseline train split")

    for batch, data, counts, review_source, human_approved in (
        (REVIEWED, human, human_counts, "football_vision_ball_review_v1", True),
        (MINED, mined, mined_counts, "assistant_full_resolution_visual_audit_v1", False),
    ):
        registry["splits"]["train"]["batches"].append(
            {
                "batch_dir": batch.relative_to(ROOT).as_posix(),
                "source_sha256": data["info"]["source_sha256"],
                "parent_source_sha256": data["info"]["parent_source_sha256"],
                "source_match_id": data["info"]["source_match_id"],
                "images": counts["images"],
                "review_status": "reviewed",
                "review_source": review_source,
                "human_approved": human_approved,
                "reviewed_annotations": counts["annotations"],
                "reviewed_negatives": counts["images"] - counts["annotations"],
            }
        )
    if held_before != json.dumps(
        [registry["splits"][name] for name in ("valid", "test")], sort_keys=True
    ):
        raise AssertionError("Held-out split changed")

    DEST.mkdir(parents=True)
    registry_path = DEST / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid")
    )

    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(
        dataset_dir=DATASET.relative_to(ROOT).as_posix(),
        split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir=CHECKPOINTS.relative_to(ROOT).as_posix(),
        initial_checkpoint=INCUMBENT.relative_to(ROOT).as_posix(),
        initial_checkpoint_sha256=sha256_file(INCUMBENT),
        epochs=2,
        run_test=False,
    )
    config["experiment"] = {
        "name": "mettarfs-reviewed-194-v1",
        "hypothesis": "Diverse reviewed new-match balls, occlusions, and negatives improve recall without increasing false positives.",
        "data_policy": "179 user-reviewed frames plus 15 assistant full-resolution-checked nearby hard frames, all from one train-only video. Seven ambiguous mined frames excluded. Earlier 118-only candidate excluded after regression.",
        "evaluation_policy": "Compare to incumbent on unchanged held-out Chelsea validation at confidence 0.74 and IoU 0.5; never access locked test or auto-promote.",
        "budget": "Two local CUDA epochs on RTX 4060; no cloud upload.",
    }
    _write_json_atomic(CONFIG, config)
    report = {
        "source_video": human["info"]["source_video"],
        "source_sha256": source_sha,
        "human_reviewed_images": human_counts["images"],
        "assistant_checked_images": mined_counts["images"],
        "assistant_excluded_ambiguous": 7,
        "human_labels_sha256": sha256_file(REVIEWED / "annotations.reviewed.coco.json"),
        "mined_labels_sha256": sha256_file(MINED / "annotations.reviewed.coco.json"),
        "visual_audit_sha256": sha256_file(audit_path),
        "valid_unchanged": True,
        "test_not_materialized": True,
        "training_started": False,
        "splits": {
            name: {
                key: manifest["splits"][name][key]
                for key in ("images", "annotations", "negative_images")
            }
            for name in manifest["materialized_splits"]
        },
    }
    _write_json_atomic(DEST / "preparation-report.json", report)
    print(json.dumps(dict(config=str(CONFIG), dataset=str(DATASET), **report), indent=2))


if __name__ == "__main__":
    main()
