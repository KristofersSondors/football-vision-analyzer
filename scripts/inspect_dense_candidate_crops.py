"""Render selected detector candidates at native resolution and 4x zoom."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    args = p.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {im["id"]: im for im in data["images"]}
    by = {}
    for candidate in data["annotations"]:
        by.setdefault(candidate["image_id"], []).append(candidate)
    panels = []
    for image_id in args.ids:
        image = images[image_id]
        pixels = cv2.imread(str(args.batch / "images" / image["file_name"]))
        panel = np.zeros((330, 320, 3), np.uint8)
        candidates = sorted(by.get(image_id, []), key=lambda c: -c.get("score", 0))
        if candidates:
            item = candidates[0]
            x, y, w, h = item["bbox"]
            left = max(0, min(pixels.shape[1] - 80, round(x + w / 2) - 40))
            top = max(0, min(pixels.shape[0] - 80, round(y + h / 2) - 40))
            crop = pixels[top:top + 80, left:left + 80]
            panel[10:330] = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(panel, (round((x-left)*4), round((y-top)*4+10)),
                          (round((x+w-left)*4), round((y+h-top)*4+10)), (255,0,255), 2)
            label = f"id {image_id} score={item['score']:.2f} x={x:.0f} y={y:.0f}"
        else:
            label = f"id {image_id} no candidate"
        cv2.putText(panel, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
        panels.append(panel)
    panels += [np.zeros_like(panels[0])] * ((-len(panels)) % 4)
    sheet = np.vstack([np.hstack(panels[i:i + 4]) for i in range(0, len(panels), 4)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet)
    print(args.output)


if __name__ == "__main__":
    main()
