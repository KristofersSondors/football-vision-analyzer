"""Generate resumable detector proposals for a dense ball-review batch.

The output is explicitly unreviewed. Proposals must not be treated as ball
positions or used for training until visual review is complete.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms, create_detector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--maximum-proposals", type=int, default=4)
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.maximum_proposals <= 0:
        raise ValueError("Chunk size and maximum proposals must be positive")
    batch = args.batch.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    annotation_path = batch / "annotations.coco.json"
    source_sha256 = sha256_file(annotation_path)
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    if data.get("info", {}).get("annotation_task") != "ball":
        raise ValueError("This tool accepts only ball batches")
    if data.get("info", {}).get("annotation_status") != "unreviewed":
        raise ValueError("Refusing to modify a reviewed batch")
    if data.get("annotations"):
        raise ValueError("Source batch must not already contain proposals")
    images = data["images"]

    project_root = Path(__file__).resolve().parents[1]
    checkpoint = project_root / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"
    checkpoint_sha256 = sha256_file(checkpoint)
    manifest_path = output / "manifest.json"
    manifest = {
        "annotation_status": "unreviewed",
        "source_annotations_sha256": source_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "inference_resolution": 896,
        "tile_rows": 2,
        "tile_columns": 2,
        "tile_overlap_ratio": 0.15,
        "threshold": 0.15,
        "maximum_proposals_per_image": args.maximum_proposals,
        "chunk_size": args.chunk_size,
        "image_count": len(images),
        "training_admitted": False,
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing proposal run has different inputs or configuration")
    else:
        _write_json_atomic(manifest_path, manifest)

    config = load_config(
        project_root / "configs/chelsea-trained-ball-v3-validation.json"
    ).ball_detector
    config = replace(
        config,
        checkpoint_path=str(checkpoint),
        inference_resolution=896,
        threshold=0.15,
        class_thresholds={0: 0.15},
        tiled_class_ids=[0],
        tile_rows=2,
        tile_columns=2,
        tile_overlap_ratio=0.15,
    )
    detector = create_detector(config)
    status_path = output / "status.json"
    try:
        for start in range(0, len(images), args.chunk_size):
            chunk_path = output / f"proposals-{start:05d}.json"
            if chunk_path.exists():
                continue
            rows = []
            for image in images[start : start + args.chunk_size]:
                pixels = cv2.imread(str(batch / "images" / image["file_name"]))
                if pixels is None:
                    raise RuntimeError(f"Could not read image {image['file_name']}")
                found = detector.detect(
                    pixels,
                    frame_index=int(image["source_frame_index"]),
                    timestamp_seconds=float(image["source_timestamp_seconds"]),
                )
                found = sorted(
                    class_aware_nms(found, iou_threshold=0.3),
                    key=lambda item: item.confidence,
                    reverse=True,
                )[: args.maximum_proposals]
                rows.append(
                    {
                        "image_id": image["id"],
                        "source_frame_index": image["source_frame_index"],
                        "proposals": [
                            {
                                "bbox": [
                                    float(hit.bbox.x1),
                                    float(hit.bbox.y1),
                                    float(hit.bbox.width),
                                    float(hit.bbox.height),
                                ],
                                "score": float(hit.confidence),
                            }
                            for hit in found
                        ],
                    }
                )
            _write_json_atomic(
                chunk_path,
                {
                    "source_annotations_sha256": source_sha256,
                    "checkpoint_sha256": checkpoint_sha256,
                    "rows": rows,
                },
            )
            done = min(start + args.chunk_size, len(images))
            _write_json_atomic(
                status_path,
                {
                    "status": "running",
                    "processed_images": done,
                    "total_images": len(images),
                    "training_admitted": False,
                },
            )
            print(f"Detector proposals: {done}/{len(images)}", flush=True)
    except BaseException as exc:
        _write_json_atomic(
            status_path,
            {
                "status": "failed",
                "error": str(exc),
                "total_images": len(images),
                "training_admitted": False,
            },
        )
        raise

    _write_json_atomic(
        status_path,
        {
            "status": "complete_unreviewed",
            "processed_images": len(images),
            "total_images": len(images),
            "training_admitted": False,
        },
    )


if __name__ == "__main__":
    main()
