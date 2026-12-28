"""Show frames where an experimental short-video ball track differs from baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def ball_frames(job: Path) -> set[int]:
    return {
        item["frame_index"]
        for line in (job / "detections.jsonl").read_text().splitlines()
        if (item := json.loads(line))["label"] == "ball"
    }


def frame(video: Path, index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, pixels = capture.read()
        if not ok:
            raise ValueError(f"Cannot read frame {index} from {video}")
        return pixels
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    new, old = ball_frames(args.new), ball_frames(args.old)
    differences = sorted(new ^ old)
    page = np.full((len(differences) * 250, 3 * 420, 3), 24, dtype=np.uint8)
    for row, index in enumerate(differences):
        for column, video in enumerate(
            [args.source, args.new / "annotated.mp4", args.old / "annotated.mp4"]
        ):
            pixels = cv2.resize(frame(video, index), (400, 225))
            page[row * 250 : row * 250 + 225, column * 420 : column * 420 + 400] = pixels
            text = [
                f"source #{index}",
                f"new {'BALL' if index in new else 'missing'}",
                f"old {'BALL' if index in old else 'missing'}",
            ][column]
            cv2.putText(
                page,
                text,
                (column * 420 + 5, row * 250 + 242),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), page, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Cannot write {args.output}")
    print(json.dumps({"new_only": sorted(new - old), "old_only": sorted(old - new)}))


if __name__ == "__main__":
    main()
