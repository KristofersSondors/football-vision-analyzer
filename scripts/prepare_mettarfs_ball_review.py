"""Sample the full user-supplied RFS/Metta video and draft ball review choices.

The 472k-frame video is an edited multi-scene source. All sampled frames remain
one train-only source group; model proposals never become training labels here.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms, create_detector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
VIDEO = Path(r"data/local\local-match.mp4")
OUTPUT = ROOT / "data/annotations/mettarfs-new-video-ball-300-20261001"
STATUS = ROOT / "outputs/mettarfs-new-video-ball-300-20261001-status.json"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-football-ball-v3-dev-896/checkpoint_final_epoch_9.pth"
EXPECTED_VIDEO_SHA256 = "f95b6c332ccb5c88f29cc437f700517cf82afecc25c922c0d5d40c30a6adfe2a"
SOURCE_GROUP = "mettarfs-user-video-20261001"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_source() -> tuple[float, int]:
    if not VIDEO.is_file() or sha256_file(VIDEO) != EXPECTED_VIDEO_SHA256:
        raise ValueError("The downloaded video has changed or is missing")
    registry = _read(ROOT / "data/annotations/contact-negative-corrections-3-v1/training-splits.json")
    for split in ("train", "valid", "test"):
        if EXPECTED_VIDEO_SHA256 in json.dumps(registry["splits"][split]):
            raise ValueError(f"This exact video is already assigned to {split}")
    capture = cv2.VideoCapture(str(VIDEO))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot decode the downloaded video")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if fps <= 0 or count < 300:
        raise ValueError("Invalid video metadata")
    return fps, count


def extract() -> None:
    if OUTPUT.exists() or STATUS.exists():
        raise FileExistsError("This review extraction already exists; refusing to overwrite")
    fps, count = _check_source()
    duration = count / fps
    # 250 independent moments cover the whole source; every fifth receives a
    # nearby frame 0.1 s later. No contiguous train/validation leakage.
    anchors = np.linspace(round(45 * fps), round((duration - 45) * fps), 250, dtype=np.int64)
    frames = sorted({int(frame) for frame in anchors} | {int(anchors[i] + round(.1 * fps)) for i in range(0, 250, 5)})
    if len(frames) != 300:
        raise AssertionError("Expected 300 unique sampled frames")
    (OUTPUT / "images").mkdir(parents=True)
    _write_json_atomic(STATUS, dict(status="extracting", extracted=0, total=len(frames), drafted=0,
                                    training_admitted=False))
    capture = cv2.VideoCapture(str(VIDEO))
    images = []
    try:
        for frame_index in frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            okay, pixels = capture.read()
            if not okay:
                raise RuntimeError(f"Could not decode frame {frame_index}")
            name = f"f{frame_index:08d}.jpg"
            if not cv2.imwrite(str(OUTPUT / "images" / name), pixels,
                               [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise RuntimeError(f"Could not write frame {frame_index}")
            images.append(dict(id=len(images)+1, file_name=name, width=int(pixels.shape[1]),
                               height=int(pixels.shape[0]), source_frame_index=frame_index,
                               source_timestamp_seconds=frame_index/fps,
                               parent_source_frame_index=frame_index,
                               parent_source_timestamp_seconds=frame_index/fps,
                               ball_visibility="unreviewed"))
            if len(images) % 20 == 0:
                _write_json_atomic(STATUS, dict(status="extracting", extracted=len(images),
                                                total=len(frames), drafted=0, training_admitted=False))
                print(f"extracted {len(images)}/{len(frames)}", flush=True)
    finally:
        capture.release()
    data = dict(info=dict(annotation_task="ball", annotation_status="unreviewed",
                          source_video=str(VIDEO), source_sha256=EXPECTED_VIDEO_SHA256,
                          parent_source_sha256=EXPECTED_VIDEO_SHA256,
                          source_match_id=SOURCE_GROUP, training_admitted=False,
                          intended_split="train_candidate_pending_review",
                          note="Edited video may contain several matches; keep the entire source in one split."),
                images=images, annotations=[], categories=[dict(id=1,name="ball")], licenses=[])
    _write_json_atomic(OUTPUT / "annotations.coco.json", data)
    _write_json_atomic(OUTPUT / "sampling-audit.json", dict(
        source_video=str(VIDEO), source_sha256=EXPECTED_VIDEO_SHA256,
        source_frame_count=count, fps=fps, duration_seconds=duration,
        sampled_images=300, independent_anchor_moments=250, adjacent_pairs=50,
        training_admitted=False, source_group=SOURCE_GROUP,
        limitation="Not all 472,201 video frames are exported; training uses diverse sampled frames. Full-frame video inference is a separate task."))
    _write_json_atomic(STATUS, dict(status="extracted", extracted=300, total=300,
                                    drafted=0, training_admitted=False))


def draft() -> None:
    if not OUTPUT.is_dir() or not (OUTPUT / "annotations.coco.json").is_file():
        raise FileNotFoundError("Run extraction first")
    if (OUTPUT / "review-state.json").exists() or (OUTPUT / "review-drafts.json").exists():
        raise ValueError("Drafts/reviews already exist; refusing to overwrite")
    data = _read(OUTPUT / "annotations.coco.json")
    if data["annotations"]:
        raise ValueError("Annotations already populated")
    config = load_config(ROOT / "configs/chelsea-trained-ball-v3-validation.json").ball_detector
    config = replace(config, checkpoint_path=str(CHECKPOINT), threshold=.15,
                     class_thresholds={0:.15}, inference_resolution=896,
                     tiled_class_ids=[0], tile_rows=2, tile_columns=2,
                     tile_overlap_ratio=.15)
    detector = create_detector(config)
    annotations, drafts = [], {}
    for index, image in enumerate(data["images"], 1):
        pixels = cv2.imread(str(OUTPUT / "images" / image["file_name"]))
        if pixels is None:
            raise RuntimeError(f"Could not read {image['file_name']}")
        detections = class_aware_nms(detector.detect(pixels,
            frame_index=image["source_frame_index"],
            timestamp_seconds=image["source_timestamp_seconds"]), iou_threshold=.3)
        detections = sorted(detections, key=lambda row: row.confidence, reverse=True)[:4]
        local = []
        for detection in detections:
            box = [detection.bbox.x1, detection.bbox.y1,
                   detection.bbox.width, detection.bbox.height]
            row = dict(id=len(annotations)+1, image_id=image["id"], category_id=1,
                       bbox=box, area=box[2]*box[3], iscrowd=0,
                       score=detection.confidence, proposal_status="unverified_model")
            annotations.append(row)
            local.append(row)
        if local and local[0]["score"] >= .55 and (len(local) == 1 or
                 local[0]["score"] - local[1]["score"] >= .2):
            chosen = local[0]
            drafts[str(image["id"])] = dict(
                visibility="visible_unspecified", bbox=chosen["bbox"],
                source_annotation_id=chosen["id"], confidence=chosen["score"],
                reason="unverified_model_suggestion: verify the active ball; beware boots, markings and spare balls")
        if index % 10 == 0:
            _write_json_atomic(STATUS, dict(status="drafting", extracted=300, total=300,
                                            drafted=index, training_admitted=False))
            print(f"drafted {index}/300", flush=True)
    data["annotations"] = annotations
    data["info"]["prelabel_checkpoint_sha256"] = sha256_file(CHECKPOINT)
    _write_json_atomic(OUTPUT / "annotations.coco.json", data)
    _write_json_atomic(OUTPUT / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(OUTPUT / "annotations.coco.json"),
        author="automatic_detector_not_visual_review", human_approved=False,
        method="2x2 tiled model; conservative provisional choice, never ground truth.", drafts=drafts))
    progress = BallAnnotationReviewStore(OUTPUT).session_payload()["progress"]
    if progress["total"] != 300 or progress["reviewed"]:
        raise AssertionError(progress)
    _write_json_atomic(STATUS, dict(status="ready_for_human_review", extracted=300,
                                    total=300, drafted=300, choices=len(drafts),
                                    proposals=len(annotations), training_admitted=False))
    print(json.dumps(dict(images=300, choices=len(drafts), proposals=len(annotations),
                          training_admitted=False)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["extract", "draft"])
    args = parser.parse_args()
    if args.phase == "extract":
        extract()
    else:
        draft()
