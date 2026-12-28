"""Create unannotated, numbered source-frame sheets for visual ball review."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frames", required=True, help="Comma-separated source frame indices")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    indices = [int(x) for x in args.frames.split(",")]
    capture = cv2.VideoCapture(str(args.video))
    tiles = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index}")
            if args.crop:
                x, y, w, h = args.crop
                frame = frame[y:y+h, x:x+w]
            tile = cv2.resize(frame, (640, round(frame.shape[0] * 640 / frame.shape[1])),
                              interpolation=cv2.INTER_NEAREST if args.crop else cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(tile, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, f"SOURCE FRAME {index}" + (f" crop {args.crop}" if args.crop else ""),
                        (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            tiles.append(tile)
    finally:
        capture.release()
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError("Could not save inspection sheet")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
