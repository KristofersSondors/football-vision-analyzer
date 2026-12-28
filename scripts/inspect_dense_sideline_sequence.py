"""Inspect every few sideline frames with candidate boxes and native pixels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--stride", type=int, default=5)
    args = p.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {im["id"]: im for im in data["images"]}
    by = {}
    for candidate in data["annotations"]:
        by.setdefault(candidate["image_id"], []).append(candidate)
    args.output.mkdir(parents=True, exist_ok=True)
    panels = []
    for image_id in range(args.start, args.end + 1, args.stride):
        im = images[image_id]
        pixels = cv2.imread(str(args.batch / "images" / im["file_name"]))
        crop = pixels[200:500, :320].copy()
        candidates = [c for c in by.get(image_id, []) if c["bbox"][0] < 320 and 200 < c["bbox"][1] < 500]
        candidates.sort(key=lambda c: -c.get("score", 0))
        for item in candidates[:3]:
            x,y,w,h = item["bbox"]
            cv2.rectangle(crop, (round(x), round(y - 200)), (round(x+w), round(y+h-200)),
                          (255, 0, 255) if item is candidates[0] else (0, 255, 255), 1)
        panel = np.zeros((325, 320, 3), np.uint8)
        panel[25:325] = crop
        label = f"id {image_id}  {im['source_timestamp_seconds']:.2f}s"
        cv2.putText(panel, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
        panels.append(panel)
    for index in range(0, len(panels), 16):
        page = panels[index:index+16]
        page += [np.zeros_like(panels[0])] * (16-len(page))
        out = args.output / f"sequence-{index//16+1:02d}.jpg"
        cv2.imwrite(str(out), np.vstack([np.hstack(page[i:i+4]) for i in range(0,16,4)]))
        print(out)


if __name__ == "__main__":
    main()
