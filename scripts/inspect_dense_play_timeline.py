"""Render full-field timeline sheets for inspecting play and camera context."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-id", type=int, default=351)
    parser.add_argument("--stride", type=int, default=60)
    args = parser.parse_args()
    source = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {int(item["id"]): item for item in source["images"]}
    args.output.mkdir(parents=True, exist_ok=True)
    panels = []
    for image_id in range(args.start_id, max(images) + 1, args.stride):
        image = images[image_id]
        pixels = cv2.imread(str(args.batch / "images" / image["file_name"]))
        if pixels is None:
            raise FileNotFoundError(image["file_name"])
        panel = np.zeros((210, 320, 3), np.uint8)
        panel[25:205] = cv2.resize(pixels, (320, 180), interpolation=cv2.INTER_AREA)
        caption = f"#{image_id}  {image['source_timestamp_seconds']:.2f}s"
        cv2.putText(panel, caption, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, .51, (255,255,255), 1)
        panels.append(panel)
    for start in range(0, len(panels), 24):
        page = panels[start:start + 24]
        page += [np.zeros_like(panels[0])] * (24 - len(page))
        sheet = np.vstack([np.hstack(page[i:i + 4]) for i in range(0, 24, 4)])
        out = args.output / f"timeline-{start // 24 + 1:02d}.jpg"
        if not cv2.imwrite(str(out), sheet):
            raise OSError(out)
        print(out, flush=True)


if __name__ == "__main__":
    main()
