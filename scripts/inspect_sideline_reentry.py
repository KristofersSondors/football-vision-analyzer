"""Compare native and CLAHE sideline crops across a suspected throw-in."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start-id", type=int, default=360)
    p.add_argument("--end-id", type=int, default=1260)
    p.add_argument("--stride", type=int, default=30)
    args = p.parse_args()
    images = {im["id"]: im for im in json.loads((args.batch / "annotations.coco.json").read_text())["images"]}
    args.output.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    panels = []
    for image_id in range(args.start_id, args.end_id + 1, args.stride):
        im = images[image_id]
        pixels = cv2.imread(str(args.batch / "images" / im["file_name"]))
        crop = pixels[170:490, 0:420]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
        panel = np.zeros((345, 840, 3), dtype=np.uint8)
        panel[25:, :420] = crop
        panel[25:, 420:] = enhanced
        cv2.putText(panel, f"id {image_id}  t={im['source_timestamp_seconds']:.2f}s  ORIGINAL / CONTRAST", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
        panels.append(panel)
    for index in range(0, len(panels), 4):
        page = panels[index:index + 4]
        page += [np.zeros_like(panels[0])] * (4 - len(page))
        out = args.output / f"sideline-{index // 4 + 1:02d}.jpg"
        cv2.imwrite(str(out), np.vstack(page))
        print(out)


if __name__ == "__main__":
    main()
