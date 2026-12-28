"""Score emitted ball observations on reviewed, same-source validation frames."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from football_vision.common.schemas import Detection
from football_vision.evaluation import evaluate_ball_predictions
from football_vision.pipeline import sha256_file
from football_vision.training import validate_coco_file


def _is_visible_ball(record: Detection, ball_label: str, *, show_untracked: bool) -> bool:
    return (
        record.label == ball_label and record.field_filter_accepted
        and record.participant_status != "off_field"
        and (show_untracked or record.track_id is not None)
    )


def evaluate(job: Path, dataset_dir: Path, output: Path) -> dict:
    job, dataset_dir, output = job.resolve(), dataset_dir.resolve(), output.resolve()
    manifest_path = job / "manifest.json"
    records_path = job / "detections.jsonl"
    annotation_path = dataset_dir / "valid/_annotations.coco.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "succeeded":
        raise ValueError("Tracking job must have succeeded")
    if manifest["configuration"].get("ball_controls") or manifest.get("kind") == "guided-ball-replay":
        raise ValueError("Human-guided jobs must not be scored as autonomous detector accuracy")
    validate_coco_file(annotation_path, require_reviewed=True, task="ball")
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    if coco["info"].get("source_sha256") != manifest["source_sha256"]:
        raise ValueError("Validation frames and tracking job must have the same source hash")
    if sha256_file(Path(manifest["source_video"])) != manifest["source_sha256"]:
        raise ValueError("Tracking source video checksum changed")
    frame_images = {}
    stride = manifest["configuration"]["processing"]["every_n_frames"]
    processed = manifest["counters"]["processed_frames"]
    for item in coco["images"]:
        frame = item.get("source_frame_index")
        if (type(frame) is not int or frame < 0 or frame % stride
                or frame >= processed * stride):
            raise ValueError("Every validation frame must be within the analyzed sampling interval")
        if frame in frame_images:
            raise ValueError("Validation source-frame indices must be unique")
        if (item["width"], item["height"]) != (
            manifest["video"]["width"], manifest["video"]["height"]
        ):
            raise ValueError("Validation dimensions differ from the analyzed video")
        frame_images[frame] = item["id"]
    predictions = []
    ball_label = manifest["configuration"]["ball_tracking"]["label"]
    show_untracked = manifest["configuration"].get("render", {}).get("show_untracked", False)
    with records_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = Detection.from_dict(json.loads(line))
            if record.detection_id.startswith(("manual-active-", "assistant-active-")):
                raise ValueError("Manual or assistant selections are not model detections")
            if record.frame_index not in frame_images or not _is_visible_ball(
                record, ball_label, show_untracked=show_untracked
            ):
                continue
            predictions.append({
                "image_id": frame_images[record.frame_index], "category_id": 1,
                "bbox": [record.bbox.x1, record.bbox.y1, record.bbox.width, record.bbox.height],
                # These observations already passed the deployed selection policy.
                # A binary score includes every emitted marker without another threshold.
                "score": 1.0, "source_confidence": record.confidence,
            })
    metrics = evaluate_ball_predictions(coco, predictions, thresholds=(0.5,), iou_threshold=0.5)
    output.mkdir(parents=True, exist_ok=False)
    prediction_path = output / "emitted-predictions.coco.json"
    prediction_path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    report = {
        "schema_version": "1.0", "task": "emitted_ball_observations", "split": "valid",
        "created_at": datetime.now(UTC).isoformat(),
        "source_job": str(job), "source_manifest_sha256": sha256_file(manifest_path),
        "records_sha256": sha256_file(records_path),
        "annotation_file": str(annotation_path), "annotation_sha256": sha256_file(annotation_path),
        "prediction_file": str(prediction_path), "prediction_sha256": sha256_file(prediction_path),
        "scoring_policy": "All display-eligible markers scored once; score=1 is binary inclusion, not model confidence.",
        "limitations": "Reviewed validation only; not independent testing, player evaluation or fresh inference.",
        "declared_pipeline_configuration": manifest["configuration"],
        **metrics,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.job, args.dataset_dir, args.output_dir)
    print(json.dumps(report["best"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
