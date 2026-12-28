"""Print detector suggestions across selected dense-review frames."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--stride", type=int, default=30)
    args = p.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    by = {}
    for proposal in data["annotations"]:
        by.setdefault(proposal["image_id"], []).append(proposal)
    for image_id in range(args.start, args.end + 1, args.stride):
        ranked = sorted(by.get(image_id, []), key=lambda item: -item.get("score", 0))[:5]
        candidates = [
            (round(item.get("score", 0), 2), [round(v, 1) for v in item["bbox"]])
            for item in ranked
        ]
        print(image_id, candidates)


if __name__ == "__main__":
    main()
