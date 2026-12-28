"""Render time-ordered, unboxed overview sheets for the next France review block."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    source = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {int(item["id"]): item for item in source["images"]}
    args.output.mkdir(parents=True, exist_ok=True)
    panels = []
    for image_id in range(args.start, args.end + 1, args.stride):
        meta = images[image_id]
        frame = cv2.imread(str(args.batch / "images" / meta["file_name"]))
        panel = np.zeros((385, 640, 3), np.uint8)
        panel[25:] = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(panel, f"id {image_id}   {meta['source_timestamp_seconds']:.2f}s", (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        panels.append(panel)
    for offset in range(0, len(panels), 6):
        page = panels[offset:offset + 6]
        page += [np.zeros_like(panels[0])] * (6 - len(page))
        output = args.output / f"overview-{offset // 6 + 1:02d}.jpg"
        cv2.imwrite(str(output), np.vstack([np.hstack(page[i:i + 2]) for i in range(0, 6, 2)]))
        print(output)


if __name__ == "__main__":
    main()
