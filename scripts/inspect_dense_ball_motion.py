"""Make native-detail time strips for dense, unreviewed detector proposals."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--start", type=int, default=0, help="Zero-based row offset")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--selection", type=Path, help="Optional provisional selected-box JSON")
    args = parser.parse_args()
    images = {
        int(item["id"]): item
        for item in json.loads((args.batch / "annotations.coco.json").read_text())["images"]
    }
    rows = json.loads(args.proposals.read_text())["rows"][args.start : args.start + args.count : args.stride]
    selected = (
        {
            int(item["image_id"]): item
            for item in json.loads(args.selection.read_text())["rows"]
        }
        if args.selection
        else {}
    )
    panels = []
    for row in rows:
        image = images[row["image_id"]]
        pixels = cv2.imread(str(args.batch / "images" / image["file_name"]))
        panel = np.zeros((300, 300, 3), np.uint8)
        proposal = None
        if args.selection:
            decision = selected.get(int(row["image_id"]))
            if decision and decision.get("bbox") is not None:
                proposal = {
                    "bbox": decision["bbox"],
                    "score": decision["detector_score"],
                }
        elif row["proposals"]:
            proposal = row["proposals"][0]
        if proposal is not None:
            x, y, w, h = proposal["bbox"]
            cx, cy = round(x + w / 2), round(y + h / 2)
            left = max(0, min(pixels.shape[1] - 70, cx - 35))
            upper = max(0, min(pixels.shape[0] - 70, cy - 35))
            crop = pixels[upper : upper + 70, left : left + 70]
            panel[20:300, 10:290] = cv2.resize(crop, (280, 280), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(
                panel,
                (round(10 + (x - left) * 4), round(20 + (y - upper) * 4)),
                (round(10 + (x + w - left) * 4), round(20 + (y + h - upper) * 4)),
                (255, 0, 255),
                2,
            )
            label = f"frame {row['source_frame_index']} p={proposal['score']:.2f}"
        else:
            label = f"frame {row['source_frame_index']} NONE"
        cv2.putText(panel, label, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        panels.append(panel)
    if not panels:
        raise ValueError("No rows selected")
    panels += [np.zeros_like(panels[0])] * ((-len(panels)) % 4)
    sheet = np.vstack([np.hstack(panels[i : i + 4]) for i in range(0, len(panels), 4)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"Could not save {args.output}")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
