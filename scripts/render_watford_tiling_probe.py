"""Render tiled-only Watford boxes for visual error audit, without test labels."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"
OUT = ROOT / "outputs/watford-spaced-test-review-250-20260929-v1/unlabeled-comparison"


def overlap(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union else 0.0


def main() -> None:
    full_path = OUT / "full-896.json"
    tiled_path = OUT / "tiled-896.json"
    full, tiled = [json.loads(path.read_text(encoding="utf-8"))
                   for path in (full_path, tiled_path)]
    if (full["checkpoint_sha256"] != tiled["checkpoint_sha256"]
            or full["source_annotations_sha256"] != tiled["source_annotations_sha256"]
            or full["fixed_confidence"] != 0.74
            or tiled["fixed_confidence"] != 0.74):
        raise ValueError("Unpaired predictions")
    coco = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    images = {item["id"]: item for item in coco["images"]}
    by_full = {item["image_id"]: item for item in full["images"]}
    rows = []
    for frame in tiled["images"]:
        image_id = frame["image_id"]
        base = by_full[image_id]["detections"]
        for candidate in frame["detections"]:
            if max((overlap(candidate["bbox"], old["bbox"]) for old in base), default=0) < 0.3:
                rows.append({
                    "image_id": image_id,
                    "source_frame_index": frame["source_frame_index"],
                    "bbox": candidate["bbox"],
                    "score": candidate["score"],
                    "full_frame_detections": len(base),
                })
    # Four highest-confidence tiled-only candidates from each 25-image slice.
    selected = []
    for start in range(1, 251, 25):
        slice_rows = [item for item in rows if start <= item["image_id"] < start + 25]
        slice_rows.sort(key=lambda item: item["score"], reverse=True)
        selected.extend(slice_rows[:4])
    selected.sort(key=lambda item: item["image_id"])
    pages = []
    for row in selected:
        image = images[row["image_id"]]
        pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
        if pixels is None:
            raise RuntimeError(f"Cannot decode {image['file_name']}")
        x, y, width, height = row["bbox"]
        center_x, center_y = round(x + width / 2), round(y + height / 2)
        size = 220
        left = max(0, min(pixels.shape[1] - size, center_x - size // 2))
        top = max(0, min(pixels.shape[0] - size, center_y - size // 2))
        crop = pixels[top:top + size, left:left + size]
        panel = np.zeros((330, 320, 3), np.uint8)
        panel[10:330] = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST)
        scale = 320 / size
        cv2.rectangle(panel, (round((x - left) * scale), round(10 + (y - top) * scale)),
                      (round((x + width - left) * scale),
                       round(10 + (y + height - top) * scale)),
                      (255, 0, 255), 2)
        cv2.putText(panel, f"#{row['image_id']} {row['score']:.2f} full:{row['full_frame_detections']}",
                    (5, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        pages.append(panel)
    sheets = []
    for offset in range(0, len(pages), 16):
        page = pages[offset:offset + 16]
        page += [np.zeros_like(pages[0])] * (16 - len(page))
        path = OUT / f"tiled-only-audit-{offset // 16 + 1:02d}.jpg"
        cv2.imwrite(str(path), np.vstack([np.hstack(page[i:i + 4])
                                          for i in range(0, 16, 4)]))
        sheets.append(str(path.relative_to(ROOT)))
    _write_json_atomic(OUT / "tiled-only-audit.json", {
        "status": "unlabeled_visual_diagnostic",
        "full_predictions_sha256": sha256_file(full_path),
        "tiled_predictions_sha256": sha256_file(tiled_path),
        "full_box_count": sum(len(item["detections"]) for item in full["images"]),
        "tiled_box_count": sum(len(item["detections"]) for item in tiled["images"]),
        "tiled_only_box_count_iou_0_3": len(rows),
        "sampled_for_visual_audit": selected,
        "contact_sheets": sheets,
        "warning": "No reviewed Watford truth exists. Extra detections cannot be scored as TP or FP without visual verification.",
    })
    print(json.dumps({"tiled_only": len(rows), "sampled": len(selected),
                      "sheets": sheets}))


if __name__ == "__main__":
    main()
