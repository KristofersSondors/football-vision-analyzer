"""Render a tracker-suggested segment as enlarged, time-ordered image crops."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {int(x["id"]): x for x in data["images"]}
    annotations = {int(x["id"]): x for x in data["annotations"]}
    trace = json.loads(args.trace.read_text())["rows"]
    rows = [
        row for row in trace
        if args.start_frame <= row["source_frame_index"] <= args.end_frame
        and (row["source_frame_index"] - args.start_frame) % args.stride == 0
    ]
    panels = []
    for row in rows:
        image = images[row["image_id"]]
        pixels = cv2.imread(str(args.batch / "images" / image["file_name"]))
        panel = np.zeros((300, 300, 3), np.uint8)
        annotation_id = row["candidate_annotation_id"]
        if annotation_id is not None:
            annotation = annotations[annotation_id]
            x, y, width, height = map(float, annotation["bbox"])
            center_x, center_y = round(x + width / 2), round(y + height / 2)
            left = max(0, min(pixels.shape[1] - 70, center_x - 35))
            top = max(0, min(pixels.shape[0] - 70, center_y - 35))
            crop = pixels[top : top + 70, left : left + 70]
            panel[20:300, 10:290] = cv2.resize(crop, (280, 280), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(
                panel,
                (round(10 + 4 * (x - left)), round(20 + 4 * (y - top))),
                (round(10 + 4 * (x + width - left)), round(20 + 4 * (y + height - top))),
                (255, 0, 255), 2,
            )
            label = f"{row['source_frame_index']} p={annotation['score']:.2f}"
        else:
            label = f"{row['source_frame_index']} NONE"
        cv2.putText(panel, label, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        panels.append(panel)
    if not panels:
        raise ValueError("No frames selected")
    panels += [np.zeros_like(panels[0])] * ((-len(panels)) % 4)
    sheet = np.vstack([np.hstack(panels[i : i + 4]) for i in range(0, len(panels), 4)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"Could not write {args.output}")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
