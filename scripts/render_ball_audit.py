from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render raw close-ups for a sample of tracked ball observations"
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-samples", type=int, default=30)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--minimum-frame", type=int, default=0)
    parser.add_argument("--maximum-frame", type=int, default=None)
    parser.add_argument("--id-prefix", default="", help="Optionally inspect only a detection source")
    return parser


def _sample_records(
    path: Path, maximum: int, minimum_frame: int, maximum_frame: int | None,
    id_prefix: str = "",
) -> list[dict[str, object]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        frame_index = int(record.get("frame_index", -1))
        if (
            record.get("label") == "ball"
            and record.get("detection_id", "").startswith(id_prefix)
            and record.get("track_id") is not None
            and frame_index >= minimum_frame
            and (maximum_frame is None or frame_index <= maximum_frame)
        ):
            records.append(record)
    if not records:
        raise ValueError("No tracked ball observations were found")
    indices = np.linspace(0, len(records) - 1, min(maximum, len(records)), dtype=int)
    return [records[index] for index in np.unique(indices)]


def main() -> int:
    args = _parser().parse_args()
    if args.maximum_samples < 1 or args.crop_size < 16:
        raise ValueError("maximum-samples must be positive and crop-size must be at least 16")
    records = _sample_records(
        args.detections.resolve(),
        args.maximum_samples,
        args.minimum_frame,
        args.maximum_frame,
        args.id_prefix,
    )
    capture = cv2.VideoCapture(str(args.video.resolve()))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {args.video}")

    tiles: list[np.ndarray] = []
    try:
        for record in records:
            frame_index = int(record["frame_index"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {frame_index}")
            bbox = record["bbox"]
            center_x = round((float(bbox["x1"]) + float(bbox["x2"])) / 2)
            center_y = round((float(bbox["y1"]) + float(bbox["y2"])) / 2)
            half = args.crop_size // 2
            padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
            center_x += half
            center_y += half
            crop = padded[
                center_y - half : center_y + half,
                center_x - half : center_x + half,
            ]
            crop = cv2.resize(crop, (288, 288), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(crop, (132, 132), (156, 156), (255, 0, 255), 2)
            cv2.putText(
                crop,
                f"f{frame_index} c={float(record['confidence']):.2f}",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            tiles.append(crop)
    finally:
        capture.release()

    columns = 6
    rows = math.ceil(len(tiles) / columns)
    blank = np.zeros_like(tiles[0])
    tiles.extend([blank] * (rows * columns - len(tiles)))
    sheet = np.vstack(
        [np.hstack(tiles[row * columns : (row + 1) * columns]) for row in range(rows)]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output.resolve()), sheet):
        raise RuntimeError(f"Could not write audit image: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
