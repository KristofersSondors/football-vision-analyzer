"""Attach completed dense detector proposals as unreviewed review suggestions.

The motion trace is diagnostic only: it is not a verified ball trajectory.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import BallTracker
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    args = parser.parse_args()
    batch = args.batch.expanduser().resolve()
    proposals_dir = args.proposals.expanduser().resolve()
    manifest = json.loads((proposals_dir / "manifest.json").read_text())
    status = json.loads((proposals_dir / "status.json").read_text())
    if status.get("status") != "complete_unreviewed":
        raise ValueError("Dense inference is incomplete")
    source = batch / "annotations.coco.json"
    if sha256_file(source) != manifest["source_annotations_sha256"]:
        raise ValueError("Source annotations have changed since inference")
    data = json.loads(source.read_text())
    if data["info"].get("annotation_status") != "unreviewed" or data["annotations"]:
        raise ValueError("Refusing to overwrite reviewed or populated annotations")
    images = data["images"]

    rows = []
    for start in range(0, len(images), manifest["chunk_size"]):
        chunk = json.loads((proposals_dir / f"proposals-{start:05d}.json").read_text())
        if (
            chunk.get("source_annotations_sha256") != manifest["source_annotations_sha256"]
            or chunk.get("checkpoint_sha256") != manifest["checkpoint_sha256"]
        ):
            raise ValueError(f"Proposal chunk {start} has different provenance")
        rows.extend(chunk["rows"])
    if len(rows) != len(images):
        raise ValueError("Proposals do not cover every image")
    for image, row in zip(images, rows):
        if (
            int(row["image_id"]) != int(image["id"])
            or int(row["source_frame_index"]) != int(image["source_frame_index"])
        ):
            raise ValueError("Proposal rows are out of order")

    annotations = []
    project_root = Path(__file__).resolve().parents[1]
    tracker_config = load_config(
        project_root / "configs/chelsea-trained-ball-v3-validation.json"
    ).ball_tracking
    tracker_config = replace(
        tracker_config,
        minimum_confidence=0.15,
        startup_confirmation_frames=3,
        require_on_field_start=False,
    )
    tracker = BallTracker(
        tracker_config,
        frame_width=images[0]["width"],
        frame_height=images[0]["height"],
    )
    trace = []
    for image, row in zip(images, rows):
        detections = []
        for proposal in row["proposals"]:
            x, y, width, height = map(float, proposal["bbox"])
            annotation = {
                "id": len(annotations) + 1,
                "image_id": image["id"],
                "category_id": 1,
                "bbox": [x, y, width, height],
                "area": width * height,
                "iscrowd": 0,
                "score": float(proposal["score"]),
                "proposal_status": "unreviewed_trained_ball",
            }
            annotations.append(annotation)
            detections.append(
                Detection(
                    detection_id=f"proposal-{annotation['id']}",
                    frame_index=int(image["source_frame_index"]),
                    timestamp_seconds=float(image["source_timestamp_seconds"]),
                    label="ball",
                    confidence=annotation["score"],
                    bbox=BoundingBox(x, y, x + width, y + height),
                )
            )
        selected = tracker.update(
            detections,
            timestamp_seconds=float(image["source_timestamp_seconds"]),
        )
        trace.append(
            {
                "image_id": image["id"],
                "source_frame_index": image["source_frame_index"],
                "candidate_annotation_id": (
                    int(selected[0].detection_id.removeprefix("proposal-"))
                    if selected
                    else None
                ),
            }
        )
    data["annotations"] = annotations
    data["info"]["prelabel_checkpoint_sha256"] = manifest["checkpoint_sha256"]
    data["info"]["prelabel_provenance"] = "dense detector proposals; unreviewed"
    data["info"]["training_admitted"] = False
    _write_json_atomic(source, data)
    _write_json_atomic(
        proposals_dir / "motion-trace-unreviewed.json",
        {
            "annotation_task": "ball",
            "annotation_status": "unreviewed",
            "source_annotations_sha256": manifest["source_annotations_sha256"],
            "review_annotations_sha256": sha256_file(source),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "note": "Tracker output is a diagnostic suggestion, not a verified ball label",
            "rows": trace,
        },
    )
    print(
        json.dumps(
            {
                "images": len(images),
                "proposals": len(annotations),
                "motion_trace_suggestions": sum(
                    item["candidate_annotation_id"] is not None for item in trace
                ),
                "training_admitted": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
