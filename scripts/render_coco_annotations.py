from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

COLORS = {
    1: (40, 210, 40),
    2: (0, 165, 255),
    3: (0, 230, 255),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render COCO boxes for annotation review")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    grouped: dict[int, list[dict]] = {}
    for annotation in data["annotations"]:
        grouped.setdefault(annotation["image_id"], []).append(annotation)
    args.output.mkdir(parents=True, exist_ok=True)

    for image_record in data["images"]:
        frame = cv2.imread(str(args.images / image_record["file_name"]))
        if frame is None:
            raise RuntimeError(f"Could not read {image_record['file_name']}")
        for annotation in grouped.get(image_record["id"], []):
            x, y, width, height = annotation["bbox"]
            point1 = (round(x), round(y))
            point2 = (round(x + width), round(y + height))
            category = int(annotation["category_id"])
            color = COLORS[category]
            cv2.rectangle(frame, point1, point2, color, 2)
            cv2.putText(
                frame,
                str(annotation["id"]),
                (point1[0], max(14, point1[1] - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        output_path = args.output / image_record["file_name"]
        if not cv2.imwrite(str(output_path), frame):
            raise RuntimeError(f"Could not write {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
