"""Render deterministic close-up samples of external labels before admitting data."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/hf-martinjolif-football-ball-detection/data"
AUDIT = ROOT / "outputs/external-dataset-audits/hf-martinjolif-football-ball-detection"


def main() -> None:
    records = defaultdict(list)
    for split in ("train", "valid", "test"):
        for path in sorted((SOURCE / split / "images").glob("*.jpg")):
            clip = path.name.split("_0_mp4-")[0]
            label_path = SOURCE / split / "labels" / f"{path.stem}.txt"
            values = label_path.read_text(encoding="utf-8").split()
            if len(values) != 5:
                raise ValueError(f"Expected exactly one box: {label_path}")
            records[clip].append((path, tuple(map(float, values[1:]))))
    samples = []
    for clip, items in sorted(records.items()):
        for index in (
            0,
            len(items) // 6,
            len(items) // 3,
            len(items) // 2,
            2 * len(items) // 3,
            5 * len(items) // 6,
            len(items) - 1,
        ):
            samples.append((clip, *items[index]))
    if len(samples) != 98:
        raise ValueError("Unexpected sample count")
    for offset in range(0, len(samples), 20):
        page = np.full((5 * 220, 4 * 220, 3), 20, dtype=np.uint8)
        for position, (clip, path, (cx, cy, bw, bh)) in enumerate(samples[offset : offset + 20]):
            pixels = cv2.imread(str(path))
            height, width = pixels.shape[:2]
            center_x, center_y = cx * width, cy * height
            box_w, box_h = bw * width, bh * height
            crop_size = max(120, round(max(box_w, box_h) * 6))
            left = max(0, min(width - crop_size, round(center_x - crop_size / 2)))
            top = max(0, min(height - crop_size, round(center_y - crop_size / 2)))
            crop = pixels[top : top + crop_size, left : left + crop_size]
            crop = cv2.resize(crop, (200, 200))
            ratio = 200 / crop_size
            x1 = round((center_x - box_w / 2 - left) * ratio)
            y1 = round((center_y - box_h / 2 - top) * ratio)
            x2 = round((center_x + box_w / 2 - left) * ratio)
            y2 = round((center_y + box_h / 2 - top) * ratio)
            cv2.rectangle(crop, (x1, y1), (x2, y2), (0, 255, 255), 2)
            row, col = divmod(position, 4)
            page[row * 220 : row * 220 + 200, col * 220 : col * 220 + 200] = crop
            caption = f"{clip} {path.stem.split('_mp4-')[1][:4]} {box_w:.0f}x{box_h:.0f}"
            cv2.putText(
                page,
                caption,
                (col * 220 + 2, row * 220 + 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (230, 230, 230),
                1,
            )
        target = AUDIT / f"label-crops-{offset // 20 + 1:02d}.jpg"
        if not cv2.imwrite(str(target), page, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"Could not write {target}")
    (AUDIT / "sample-audit.json").write_text(
        json.dumps(
            {
                "sampled_images": len(samples),
                "per_clip": 7,
                "purpose": "visual screen, not full label certification",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
