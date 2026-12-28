"""Extract new hard moments near reviewed errors; proposals are not training labels."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms, create_detector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
VIDEO = Path(r"data/local\local-match.mp4")
OUTPUT = ROOT / "data/annotations/mettarfs-hard-mining-22-v1"
EXPECTED_SHA256 = "f95b6c332ccb5c88f29cc437f700517cf82afecc25c922c0d5d40c30a6adfe2a"
POSITIVE_ANCHORS = (
    96435,
    120806,
    147052,
    192044,
    205167,
    237037,
    265164,
    276406,
    304527,
    312031,
    347645,
    447004,
)
NEGATIVE_ANCHORS = (
    349520,
    435756,
    300777,
    364517,
    321405,
    445129,
    267033,
    58941,
    295153,
    297028,
)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Mining batch already exists: {OUTPUT}")
    if not VIDEO.is_file() or sha256_file(VIDEO) != EXPECTED_SHA256:
        raise ValueError("Source video is missing or changed")
    source = json.loads(
        (
            ROOT
            / "data/annotations/mettarfs-pending-review-182-v1"
            / "annotations.reviewed.coco.json"
        ).read_text(encoding="utf-8")
    )
    if source["info"]["source_sha256"] != EXPECTED_SHA256:
        raise ValueError("Reviewed source does not match video")
    used = {item["source_frame_index"] for item in source["images"]}
    assistant = json.loads(
        (
            ROOT
            / "data/annotations/mettarfs-assistant-clear-ball-v1"
            / "annotations.reviewed.coco.json"
        ).read_text(encoding="utf-8")
    )
    used.update(item["source_frame_index"] for item in assistant["images"])
    frame_plan = [
        (anchor + 30, anchor, "near_reviewed_visible_hard_case") for anchor in POSITIVE_ANCHORS
    ]
    frame_plan += [
        (anchor + 30, anchor, "near_reviewed_false_positive") for anchor in NEGATIVE_ANCHORS
    ]
    if len({frame for frame, _, _ in frame_plan}) != 22 or any(
        frame in used for frame, _, _ in frame_plan
    ):
        raise ValueError("Mined frame overlaps existing review")
    config = load_config(ROOT / "configs/chelsea-trained-ball-v3-validation.json").ball_detector
    detector = create_detector(
        replace(
            config,
            checkpoint_path=str(
                ROOT
                / "models/checkpoints/rfdetr-small-football-ball-v3-dev-896"
                / "checkpoint_final_epoch_9.pth"
            ),
            threshold=0.15,
            class_thresholds={0: 0.15},
            inference_resolution=896,
            tiled_class_ids=[0],
            tile_rows=2,
            tile_columns=2,
            tile_overlap_ratio=0.15,
        )
    )
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError("Could not open source video")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        capture.release()
        raise RuntimeError("Invalid source frame rate")
    (OUTPUT / "images").mkdir(parents=True)
    images: list[dict] = []
    proposals: list[dict] = []
    try:
        for frame_index, anchor, reason in frame_plan:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            okay, pixels = capture.read()
            if not okay:
                raise RuntimeError(f"Could not decode source frame {frame_index}")
            filename = f"f{frame_index:08d}.jpg"
            if not cv2.imwrite(
                str(OUTPUT / "images" / filename), pixels, [cv2.IMWRITE_JPEG_QUALITY, 94]
            ):
                raise RuntimeError(f"Could not save source frame {frame_index}")
            image_id = len(images) + 1
            images.append(
                {
                    "id": image_id,
                    "file_name": filename,
                    "width": pixels.shape[1],
                    "height": pixels.shape[0],
                    "source_frame_index": frame_index,
                    "source_timestamp_seconds": frame_index / fps,
                    "parent_source_frame_index": frame_index,
                    "parent_source_timestamp_seconds": frame_index / fps,
                    "ball_visibility": "unreviewed",
                    "anchor_frame_index": anchor,
                    "mining_reason": reason,
                }
            )
            detections = class_aware_nms(
                detector.detect(
                    pixels,
                    frame_index=frame_index,
                    timestamp_seconds=frame_index / fps,
                ),
                iou_threshold=0.3,
            )
            for detection in sorted(detections, key=lambda item: -item.confidence)[:4]:
                box = [
                    detection.bbox.x1,
                    detection.bbox.y1,
                    detection.bbox.width,
                    detection.bbox.height,
                ]
                proposals.append(
                    {
                        "id": len(proposals) + 1,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": box,
                        "area": box[2] * box[3],
                        "iscrowd": 0,
                        "score": detection.confidence,
                        "proposal_status": "unverified_model",
                    }
                )
            print(
                f"Mined {image_id}/22 frame {frame_index}: "
                f"{sum(item['image_id'] == image_id for item in proposals)} proposals",
                flush=True,
            )
    finally:
        capture.release()
    _write_json_atomic(
        OUTPUT / "annotations.coco.json",
        {
            "info": {
                "annotation_task": "ball",
                "annotation_status": "unreviewed",
                "source_video": str(VIDEO),
                "source_sha256": EXPECTED_SHA256,
                "parent_source_sha256": EXPECTED_SHA256,
                "source_match_id": "mettarfs-user-video-20261001",
                "training_admitted": False,
                "note": "Model proposals are not labels; each mined frame needs visual review.",
            },
            "images": images,
            "annotations": proposals,
            "categories": [{"id": 1, "name": "ball"}],
            "licenses": [],
        },
    )
    _write_json_atomic(
        OUTPUT / "mining-audit.json",
        {
            "source_sha256": EXPECTED_SHA256,
            "parent_reviewed_images": 179,
            "existing_assistant_images": 118,
            "mined_images": len(images),
            "model_proposals": len(proposals),
            "training_admitted": False,
            "anchor_offset_frames": 30,
        },
    )


if __name__ == "__main__":
    main()
