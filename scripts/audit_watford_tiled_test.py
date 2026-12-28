"""Render frozen Watford tiled-test mistakes without changing labels or training data."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/training-experiments/watford-one-time-tiled-test-v2"
DATASET = ROOT / "data/processed/football-ball-watford-one-time-tiled-test-v2/test"
OUT = BASE / "error-audit"


def iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)
    area = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - area
    return area / union if union else 0.0


def crop(frame: np.ndarray, box: list[float], label: str, other: list[float] | None) -> np.ndarray:
    x, y, w, h = map(float, box)
    cx, cy = round(x + w / 2), round(y + h / 2)
    side = 240
    left = max(0, min(frame.shape[1] - side, cx - side // 2))
    top = max(0, min(frame.shape[0] - side, cy - side // 2))
    patch = frame[top : top + side, left : left + side].copy()
    cv2.rectangle(patch, (round(x - left), round(y - top)),
                  (round(x + w - left), round(y + h - top)), (255, 0, 255), 2)
    if other is not None:
        ox, oy, ow, oh = map(float, other)
        cv2.rectangle(patch, (round(ox - left), round(oy - top)),
                      (round(ox + ow - left), round(oy + oh - top)), (255, 255, 0), 2)
    cv2.rectangle(patch, (0, 0), (side, 28), (0, 0, 0), -1)
    cv2.putText(patch, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.47,
                (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.resize(patch, (360, 360), interpolation=cv2.INTER_NEAREST)


def save_sheets(kind: str, tiles: list[np.ndarray]) -> None:
    for start in range(0, len(tiles), 24):
        page = tiles[start : start + 24]
        page += [np.zeros_like(page[0])] * (24 - len(page))
        sheet = np.vstack([np.hstack(page[row : row + 4]) for row in range(0, 24, 4)])
        path = OUT / f"{kind}-{start // 24 + 1:02d}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(path)


def main() -> None:
    comparison = json.loads((BASE / "comparison.json").read_text(encoding="utf-8"))
    report = json.loads((BASE / "tiled_896/report.json").read_text(encoding="utf-8"))
    labels_path = DATASET / "_annotations.coco.json"
    predictions_path = BASE / "tiled_896/predictions.coco.json"
    if (comparison["status"] != "completed_one_time_test"
            or sha256_file(labels_path) != comparison["test_annotations_sha256"]
            or sha256_file(predictions_path) != report["prediction_sha256"]):
        raise ValueError("Frozen test artifacts changed")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    images = {row["id"]: row for row in labels["images"]}
    truths = {row["image_id"]: row for row in labels["annotations"]}
    by_image: dict[int, list[dict]] = {image_id: [] for image_id in images}
    for pred in predictions:
        if pred["score"] >= comparison["fixed_confidence_threshold"]:
            by_image[pred["image_id"]].append(pred)
    records = []
    false_tiles, miss_tiles = [], []
    for image_id, image in images.items():
        truth = truths.get(image_id)
        preds = by_image[image_id]
        frame = cv2.imread(str(DATASET / image["file_name"]))
        if frame is None:
            raise FileNotFoundError(image["file_name"])
        matched = False
        for pred in preds:
            overlap = iou(pred["bbox"], truth["bbox"]) if truth else 0.0
            if overlap >= 0.5 and not matched:
                matched = True
                continue
            record = dict(kind="false_positive", image_id=image_id,
                          source_frame_index=image.get("source_frame_index"),
                          visibility=image["ball_visibility"], score=pred["score"],
                          predicted_bbox=pred["bbox"],
                          reviewed_bbox=truth["bbox"] if truth else None,
                          iou_with_reviewed_ball=overlap)
            records.append(record)
            false_tiles.append(crop(frame, pred["bbox"],
                                    f"FP {image_id} {pred['score']:.2f} {image['ball_visibility']}",
                                    truth["bbox"] if truth else None))
        if truth and not matched:
            records.append(dict(kind="false_negative", image_id=image_id,
                                source_frame_index=image.get("source_frame_index"),
                                visibility=image["ball_visibility"],
                                reviewed_bbox=truth["bbox"],
                                highest_prediction_score=max((p["score"] for p in preds),
                                                             default=None)))
            miss_tiles.append(crop(frame, truth["bbox"],
                                   f"MISS {image_id} {image['ball_visibility']}", None))
    fp = sum(row["kind"] == "false_positive" for row in records)
    fn = sum(row["kind"] == "false_negative" for row in records)
    if (fp, fn) != (comparison["tiled_896"]["false_positives"],
                    comparison["tiled_896"]["false_negatives"]):
        raise ValueError(f"Audit counts {(fp, fn)} differ from frozen evaluation")
    OUT.mkdir(exist_ok=False)
    save_sheets("false-positives", false_tiles)
    save_sheets("misses", miss_tiles)
    _write_json_atomic(OUT / "errors.json", dict(
        source="frozen_test_diagnostics_not_training_labels",
        reviewed_annotations_sha256=sha256_file(labels_path),
        predictions_sha256=sha256_file(predictions_path),
        false_positives=fp, false_negatives=fn, records=records))
    print(f"Audited {fp} false positives and {fn} misses in {OUT}")


if __name__ == "__main__":
    main()
