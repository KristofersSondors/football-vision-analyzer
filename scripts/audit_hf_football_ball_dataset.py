"""Read-only label and source-group audit of the pinned external ball dataset."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/hf-martinjolif-football-ball-detection/data"
OUTPUT = ROOT / "outputs/external-dataset-audits/hf-martinjolif-football-ball-detection"
REVISION = "1341bc97314029853764141e6f9fffca1fed8bd8"
PATTERN = re.compile(r"^(?P<clip>[a-z0-9]+)_0_mp4-(?P<frame>\d+)_jpg\.rf\.[a-f0-9]+$")


def main() -> None:
    if (OUTPUT / "audit.json").exists():
        raise FileExistsError("Audit already exists; refusing overwrite")
    records = []
    by_clip = defaultdict(list)
    errors = []
    for split in ("train", "valid", "test"):
        images = sorted((SOURCE / split / "images").glob("*.jpg"))
        labels = sorted((SOURCE / split / "labels").glob("*.txt"))
        if {path.stem for path in images} != {path.stem for path in labels}:
            raise ValueError(f"Image-label filenames differ in {split}")
        for image_path in images:
            label_path = SOURCE / split / "labels" / f"{image_path.stem}.txt"
            match = PATTERN.match(image_path.stem)
            if match is None:
                raise ValueError(f"Unexpected image name: {image_path.name}")
            pixels = cv2.imread(str(image_path))
            if pixels is None:
                raise ValueError(f"Cannot read {image_path}")
            height, width = pixels.shape[:2]
            boxes = []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) != 5 or values[0] != "0":
                    errors.append(f"Bad label line in {label_path}")
                    continue
                center_x, center_y, box_w, box_h = map(float, values[1:])
                if not (
                    0 < box_w <= 1
                    and 0 < box_h <= 1
                    and 0 <= center_x - box_w / 2
                    and center_x + box_w / 2 <= 1
                    and 0 <= center_y - box_h / 2
                    and center_y + box_h / 2 <= 1
                ):
                    errors.append(f"Invalid normalized box in {label_path}")
                    continue
                boxes.append([center_x, center_y, box_w, box_h])
            record = {
                "split": split,
                "name": image_path.name,
                "clip": match["clip"],
                "frame": int(match["frame"]),
                "width": width,
                "height": height,
                "boxes": boxes,
            }
            records.append(record)
            by_clip[match["clip"]].append(record)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for page_number, clips in enumerate((sorted(by_clip)[0:7], sorted(by_clip)[7:14]), start=1):
        page = np.full((len(clips) * 260, 3 * 420, 3), 25, dtype=np.uint8)
        for row, clip in enumerate(clips):
            examples = sorted(by_clip[clip], key=lambda item: item["frame"])
            examples = [examples[0], examples[len(examples) // 2], examples[-1]]
            for col, example in enumerate(examples):
                path = SOURCE / example["split"] / "images" / example["name"]
                pixels = cv2.imread(str(path))
                for cx, cy, bw, bh in example["boxes"]:
                    x1 = round((cx - bw / 2) * example["width"])
                    y1 = round((cy - bh / 2) * example["height"])
                    x2 = round((cx + bw / 2) * example["width"])
                    y2 = round((cy + bh / 2) * example["height"])
                    cv2.rectangle(pixels, (x1, y1), (x2, y2), (0, 255, 255), 4)
                resized = cv2.resize(pixels, (420, 235))
                page[row * 260 : row * 260 + 235, col * 420 : (col + 1) * 420] = resized
                caption = (
                    f"{clip} f{example['frame']} {example['split']} {len(example['boxes'])} ball"
                )
                cv2.putText(
                    page,
                    caption,
                    (col * 420 + 5, row * 260 + 253),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (230, 230, 230),
                    1,
                )
        cv2.imwrite(str(OUTPUT / f"clips-{page_number:02d}.jpg"), page)
    report = {
        "source_repo": "martinjolif/football-ball-detection",
        "pinned_revision": REVISION,
        "license_declared": "CC BY 4.0",
        "images": len(records),
        "boxes": sum(len(item["boxes"]) for item in records),
        "no_ball_images": sum(not item["boxes"] for item in records),
        "split_counts": dict(Counter(item["split"] for item in records)),
        "clip_counts": {
            clip: dict(Counter(item["split"] for item in items))
            for clip, items in sorted(by_clip.items())
        },
        "image_sizes": {
            f"{w}x{h}": n
            for (w, h), n in Counter((item["width"], item["height"]) for item in records).items()
        },
        "errors": errors,
        "warning": "All 14 apparent source clips appear in every vendor split; native splits are temporally leaky and not an independent evaluation. Inspect labels visually before any training admission.",
        "training_admitted": False,
    }
    _write_json_atomic(OUTPUT / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
