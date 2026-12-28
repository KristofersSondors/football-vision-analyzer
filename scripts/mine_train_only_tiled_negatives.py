"""Find tiled false-alarm candidates in reviewed, train-assigned negative frames.

This is a diagnostic pool, not a training export: a saved negative label can
still be wrong, and every candidate must be checked before augmentation.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.training.integrity import sha256_file, verify_frozen_dataset
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/processed/football-ball-contact-v1"
REGISTRY = ROOT / "data/annotations/contact-training-round-v1/training-splits.json"
CONFIG = ROOT / "configs/ball-resolution-probe-tiled-896.json"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"
OUT = ROOT / "outputs/training-experiments/contact-train-tiled-negative-mining-v1"


def tile(frame: np.ndarray, box: list[float], label: str) -> np.ndarray:
    x, y, w, h = box
    cx, cy = round(x + w / 2), round(y + h / 2)
    side = 240
    left = max(0, min(frame.shape[1] - side, cx - side // 2))
    top = max(0, min(frame.shape[0] - side, cy - side // 2))
    patch = frame[top : top + side, left : left + side].copy()
    cv2.rectangle(patch, (round(x - left), round(y - top)),
                  (round(x + w - left), round(y + h - top)), (255, 0, 255), 2)
    cv2.rectangle(patch, (0, 0), (side, 30), (0, 0, 0), -1)
    cv2.putText(patch, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.resize(patch, (360, 360), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite candidate audit: {OUT}")
    verify_frozen_dataset(DATASET, registry_path=REGISTRY, project_root=ROOT,
                          task="ball", splits=("train",))
    labels_path = DATASET / "train/_annotations.coco.json"
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    positive_ids = {row["image_id"] for row in data["annotations"]}
    negatives = [row for row in data["images"] if row["id"] not in positive_ids]
    if len(negatives) < 100 or any(row.get("review_status") != "reviewed" for row in negatives):
        raise ValueError("Expected a fully reviewed train-only negative pool")
    if sha256_file(CHECKPOINT) != "0295f9ff5b46ceb49863a5e5ab647667538eb0478c7bafbce1ec0d53a1adaa2a":
        raise ValueError("Frozen contact checkpoint changed")
    cfg = load_config(CONFIG).ball_detector
    cfg = replace(cfg, checkpoint_path=str(CHECKPOINT), inference_resolution=896,
                  threshold=0.74, class_thresholds={0: 0.74})
    detector = RFDETRDetector(cfg)
    OUT.mkdir(parents=True)
    records = []
    for number, row in enumerate(negatives, 1):
        image_path = DATASET / "train" / row["file_name"]
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(image_path)
        predictions = class_aware_nms(
            detector.detect(frame, frame_index=row["source_frame_index"],
                            timestamp_seconds=row["source_timestamp_seconds"]),
            iou_threshold=cfg.nms_iou_threshold)
        for pred in predictions:
            record = dict(image_id=row["id"], file_name=row["file_name"],
                          source_frame_index=row["source_frame_index"],
                          timestamp_seconds=row["source_timestamp_seconds"],
                          original_visibility=row["ball_visibility"],
                          score=pred.confidence,
                          bbox=[pred.bbox.x1, pred.bbox.y1,
                                pred.bbox.x2 - pred.bbox.x1,
                                pred.bbox.y2 - pred.bbox.y1])
            records.append(record)
        if number % 25 == 0:
            print(f"Scanned {number}/{len(negatives)} train-only negatives; "
                  f"{len(records)} detector candidates", flush=True)
    records.sort(key=lambda row: row["score"], reverse=True)
    tiles = []
    for record in records:
        frame = cv2.imread(str(DATASET / "train" / record["file_name"]))
        tiles.append(tile(frame, record["bbox"],
                          f"id{record['image_id']} score{record['score']:.2f}"))
    for start in range(0, len(tiles), 24):
        page = tiles[start : start + 24]
        page += [np.zeros_like(page[0])] * (24 - len(page))
        sheet = np.vstack([np.hstack(page[row : row + 4]) for row in range(0, 24, 4)])
        path = OUT / f"candidate-contact-{start // 24 + 1:02d}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(path)
    _write_json_atomic(OUT / "candidates.json", dict(
        status="requires_visual_identity_review_not_training_labels",
        split="train", negative_images_scanned=len(negatives),
        candidates=len(records), config_sha256=sha256_file(CONFIG),
        checkpoint_sha256=sha256_file(CHECKPOINT), labels_sha256=sha256_file(labels_path),
        source_registry_sha256=sha256_file(REGISTRY), records=records))
    print(f"Found {len(records)} candidate false alarms in {len(negatives)} "
          "reviewed train-only negatives", flush=True)


if __name__ == "__main__":
    main()
