"""Draw time-ordered ball proposal sheets without accepting any labels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0, help="Zero-based item offset")
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    proposals_by_image = {}
    for proposal in data["annotations"]:
        proposals_by_image.setdefault(proposal["image_id"], []).append(proposal)
    args.output.mkdir(parents=True, exist_ok=True)
    panels = []
    for image in data["images"][args.start : args.start + args.count]:
        pixels = cv2.imread(str(args.batch / "images" / image["file_name"]))
        if pixels is None:
            raise RuntimeError(f"Missing image {image['file_name']}")
        proposals = sorted(
            proposals_by_image.get(image["id"], []),
            key=lambda item: float(item.get("score", 0)),
            reverse=True,
        )
        panel = np.zeros((360, 300, 3), np.uint8)
        panel[25:160] = cv2.resize(pixels, (300, 135), interpolation=cv2.INTER_AREA)
        if proposals:
            top = proposals[0]
            x, y, w, h = map(float, top["bbox"])
            cx, cy = round(x + w / 2), round(y + h / 2)
            left = max(0, min(pixels.shape[1] - 100, cx - 50))
            upper = max(0, min(pixels.shape[0] - 100, cy - 50))
            patch = pixels[upper : upper + 100, left : left + 100]
            detail = cv2.resize(patch, (200, 200), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(
                detail,
                (round(2 * (x - left)), round(2 * (y - upper))),
                (round(2 * (x + w - left)), round(2 * (y + h - upper))),
                (255, 0, 255),
                1,
            )
            panel[160:360, 50:250] = detail
            label = f"#{image['id']} t={image['source_timestamp_seconds']:.1f} p={top.get('score', 0):.2f}"
        else:
            label = f"#{image['id']} t={image['source_timestamp_seconds']:.1f} NONE"
        cv2.putText(panel, label, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1)
        panels.append(panel)
    if not panels:
        raise ValueError("No frames selected")
    for start in range(0, len(panels), 12):
        group = panels[start : start + 12]
        group += [np.zeros_like(panels[0])] * ((-len(group)) % 3)
        sheet = np.vstack([np.hstack(group[i : i + 3]) for i in range(0, len(group), 3)])
        path = args.output / f"sheet-{args.start + start:04d}.jpg"
        if not cv2.imwrite(str(path), sheet):
            raise RuntimeError(f"Could not write {path}")
        print(path, flush=True)


if __name__ == "__main__":
    main()
