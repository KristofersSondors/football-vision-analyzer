"""Render a short, explicitly unapproved ball-flight overlay for inspection."""

import argparse
import json
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    images = {int(item["id"]): item for item in data["images"]}
    decisions = json.loads(args.seed.read_text())["rows"]
    first = images[int(decisions[0]["image_id"])]
    fps = float(data["info"]["source_fps"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (int(first["width"]), int(first["height"])),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not open output video")
    try:
        for decision in decisions:
            image = images[int(decision["image_id"])]
            frame = cv2.imread(str(args.batch / "images" / image["file_name"]))
            if frame is None:
                raise RuntimeError(f"Missing image {image['file_name']}")
            bbox = decision["bbox"]
            if bbox is not None:
                x, y, width, height = map(float, bbox)
                center = (round(x + width / 2), round(y + height / 2))
                cv2.circle(frame, center, 23, (0, 255, 255), 2)
                cv2.rectangle(
                    frame, (round(x), round(y)),
                    (round(x + width), round(y + height)), (255, 0, 255), 2,
                )
                status = "PROVISIONAL BALL BOX"
            else:
                status = "UNCERTAIN - NO BOX"
            cv2.rectangle(frame, (0, 0), (580, 42), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"{status} | frame {decision['source_frame_index']} | APPROVAL REQUIRED",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
            )
            writer.write(frame)
    finally:
        writer.release()
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
