"""Render all dense review frames with provisional boxes and unresolved spans."""

import argparse
import json
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.batch / "annotations.coco.json").read_text())
    drafts = json.loads((args.batch / "review-drafts.json").read_text())["drafts"]
    images = data["images"]
    fps = float(data["info"]["source_fps"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (int(images[0]["width"]), int(images[0]["height"])),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create preview video")
    try:
        for offset, image in enumerate(images):
            frame = cv2.imread(str(args.batch / "images" / image["file_name"]))
            if frame is None:
                raise RuntimeError(f"Could not read {image['file_name']}")
            draft = drafts.get(str(image["id"]))
            if draft:
                x, y, width, height = map(float, draft["bbox"])
                center = (round(x + width / 2), round(y + height / 2))
                cv2.circle(frame, center, 22, (0, 255, 255), 2)
                cv2.rectangle(
                    frame, (round(x), round(y)),
                    (round(x + width), round(y + height)), (255, 0, 255), 2,
                )
                state = "PROVISIONAL BALL - CHECK BOX"
            else:
                state = "UNRESOLVED - NO BALL DECISION"
            cv2.rectangle(frame, (0, 0), (710, 46), (15, 15, 15), -1)
            cv2.putText(
                frame,
                f"{offset / fps:05.1f}s  {state}  |  NOT TRAINING DATA",
                (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
            )
            writer.write(frame)
            if (offset + 1) % 600 == 0:
                print(f"Rendered {offset + 1}/{len(images)}", flush=True)
    finally:
        writer.release()
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
