"""Render local source-pixel crops around provisional review boxes for audit."""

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
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--reviewed", action="store_true", help="Inspect saved human labels instead of drafts")
    parser.add_argument("--draft-path", type=Path, help="Inspect an alternate provisional draft sidecar")
    parser.add_argument("--crop-size", type=int, default=80)
    args = parser.parse_args()
    source = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {int(item["id"]): item for item in source["images"]}
    if args.reviewed:
        reviewed = json.loads((args.batch / "annotations.reviewed.coco.json").read_text())
        annotations = {int(item["image_id"]): item["bbox"] for item in reviewed["annotations"]}
        choices = {str(int(item["id"])): {"bbox": annotations.get(int(item["id"])),
                   "visibility": item["ball_visibility"]} for item in reviewed["images"]}
    else:
        draft_path = args.draft_path or args.batch / "review-drafts.json"
        choices = json.loads(draft_path.read_text())["drafts"]
    args.output.mkdir(parents=True, exist_ok=True)
    panels = []
    for image_id in range(args.start, args.end + 1, args.stride):
        choice = choices.get(str(image_id))
        if choice is None:
            continue
        if choice["bbox"] is None:
            continue
        image = images[image_id]
        pixels = cv2.imread(str(args.batch / "images" / image["file_name"]))
        x, y, width, height = choice["bbox"]
        center_x, center_y = round(x + width / 2), round(y + height / 2)
        size = args.crop_size
        left = max(0, min(pixels.shape[1] - size, center_x - size // 2))
        top = max(0, min(pixels.shape[0] - size, center_y - size // 2))
        crop = pixels[top:top + size, left:left + size]
        panel = np.zeros((330, 320, 3), np.uint8)
        panel[10:330] = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST)
        scale = 320 / size
        cv2.rectangle(panel, (round((x - left) * scale), round(10 + (y - top) * scale)),
                      (round((x + width - left) * scale), round(10 + (y + height - top) * scale)),
                      (255, 0, 255), 2)
        cv2.putText(panel, f"id {image_id} {choice['visibility']}", (4, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
        panels.append(panel)
    for offset in range(0, len(panels), 16):
        page = panels[offset:offset + 16]
        page += [np.zeros_like(panels[0])] * (16 - len(page))
        output = args.output / f"crops-{offset // 16 + 1:02d}.jpg"
        cv2.imwrite(str(output), np.vstack([np.hstack(page[i:i + 4]) for i in range(0, 16, 4)]))
        print(output)


if __name__ == "__main__":
    main()
