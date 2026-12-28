"""Extract every source frame of a two-minute France passage for ball review.

This creates *unreviewed* images only. No detector output or training admission is
implied. Sequential decoding avoids thousands of expensive random-access seeks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, default=600.0)
    parser.add_argument("--duration-seconds", type=float, default=120.0)
    args = parser.parse_args()

    video = args.video.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite a nonempty review batch: {output}")
    if args.start_seconds < 0 or args.duration_seconds <= 0:
        raise ValueError("Start must be nonnegative and duration positive")

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        raise ValueError("Video does not report a positive frame rate")
    start_frame = round(args.start_seconds * fps)
    end_frame = round((args.start_seconds + args.duration_seconds) * fps)
    if start_frame < 0 or end_frame > frame_count:
        raise ValueError("Requested passage is outside the source video")

    images_dir = output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    status_path = output / "extraction-status.json"
    _write_json_atomic(
        status_path,
        {
            "status": "running",
            "extracted": 0,
            "total": end_frame - start_frame,
            "training_admitted": False,
        },
    )
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    images = []
    try:
        for frame_index in range(start_frame, end_frame):
            ok, pixels = capture.read()
            if not ok:
                raise RuntimeError(f"Could not decode source frame {frame_index}")
            filename = f"frame-{frame_index:08d}.jpg"
            if not cv2.imwrite(
                str(images_dir / filename), pixels, [cv2.IMWRITE_JPEG_QUALITY, 88]
            ):
                raise RuntimeError(f"Could not write {filename}")
            images.append(
                {
                    "id": len(images) + 1,
                    "file_name": filename,
                    "width": int(pixels.shape[1]),
                    "height": int(pixels.shape[0]),
                    "source_frame_index": frame_index,
                    "source_timestamp_seconds": frame_index / fps,
                    "parent_source_frame_index": frame_index,
                    "parent_source_timestamp_seconds": frame_index / fps,
                    "ball_visibility": "unreviewed",
                }
            )
            if len(images) % 300 == 0:
                _write_json_atomic(
                    status_path,
                    {
                        "status": "running",
                        "extracted": len(images),
                        "total": end_frame - start_frame,
                        "training_admitted": False,
                    },
                )
                print(f"Extracted {len(images)}/{end_frame - start_frame}", flush=True)
    except BaseException as exc:
        _write_json_atomic(
            status_path,
            {
                "status": "failed",
                "extracted": len(images),
                "total": end_frame - start_frame,
                "error": str(exc),
                "training_admitted": False,
            },
        )
        raise
    finally:
        capture.release()

    source_digest = sha256_file(video)
    _write_json_atomic(
        output / "annotations.coco.json",
        {
            "info": {
                "annotation_task": "ball",
                "annotation_status": "unreviewed",
                "source_video": str(video),
                "source_sha256": source_digest,
                "parent_source_sha256": source_digest,
                "source_match_id": "france-v-united-states-2019-wwc",
                "sampling_policy": "Every frame in a contiguous two-minute passage",
                "start_seconds": args.start_seconds,
                "duration_seconds": args.duration_seconds,
                "source_fps": fps,
                "training_admitted": False,
                "intended_split": "train",
            },
            "images": images,
            "annotations": [],
            "categories": [{"id": 1, "name": "ball"}],
            "licenses": [],
        },
    )
    _write_json_atomic(
        status_path,
        {
            "status": "extracted_unreviewed",
            "extracted": len(images),
            "total": len(images),
            "training_admitted": False,
        },
    )
    print(f"Ready for annotation: {output} ({len(images)} frames)", flush=True)


if __name__ == "__main__":
    main()
