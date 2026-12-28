"""Render actual fixed-camera before/after observations, not ground-truth boxes."""

from __future__ import annotations

import colorsys
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking/day-pitch-calibration-v1"
OUT = BASE / "preview"
VIDEO = ROOT / "data/external/player-identities/soccertrack-multimatch-v1/118575/118575.mp4"
WIDTH, HEIGHT = 1920, 1240
IMAGE_HEIGHT = 506


def records(path):
    result = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["track_id"] is not None:
            result[row["frame_index"]].append(row)
    return result


def text(image, message, point, *, size=0.7, colour=(225, 238, 232)):
    cv2.putText(image, message, point, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def panel(image, rows):
    height, width = image.shape[:2]
    result = cv2.resize(image, (WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    for row in rows:
        box = row["bbox"]
        x1, x2 = [round(box[k] * WIDTH / width) for k in ["x1", "x2"]]
        y1, y2 = [round(box[k] * IMAGE_HEIGHT / height) for k in ["y1", "y2"]]
        rgb = colorsys.hsv_to_rgb((row["track_id"] * 0.61803398875) % 1, 0.65, 1)
        colour = tuple(round(c * 255) for c in reversed(rgb))
        cv2.rectangle(result, (x1, y1), (x2, y2), colour, 1, cv2.LINE_AA)
        cv2.putText(
            result,
            str(row["track_id"]),
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            result,
            str(row["track_id"]),
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            colour,
            1,
            cv2.LINE_AA,
        )
    return result


def main():
    OUT.mkdir(exist_ok=False)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Local FFmpeg is required")
    source = OUT / "comparison-source.mp4"
    target = OUT / "player-pitch-comparison.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise ValueError("Cannot create preview")
    capture = cv2.VideoCapture(str(VIDEO))
    measured = 0
    try:
        for stage in ["screen", "confirm"]:
            report = json.loads((BASE / stage / "comparison.json").read_text())
            frames = report["frames"]
            batches = [
                records(BASE / stage / f"{arm}.jsonl")
                for arm in ["ungated-bytetrack", "pitch-bytetrack"]
            ]
            raw_file = (
                ROOT
                / "outputs/player-tracking/runtime-memory-v1/day-validation-118575/inputs/raw-detections.jsonl"
                if stage == "screen"
                else BASE / stage / "raw-detections.jsonl"
            )
            raw = {
                row["detection_id"]: row
                for line in raw_file.read_text().splitlines()
                for row in json.loads(line)["detections"]
            }
            capture.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
            for frame in frames:
                ok, image = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Missing/misaligned source video frame")
                canvas = np.full((HEIGHT, WIDTH, 3), (25, 24, 15), np.uint8)
                text(canvas, "FOOTBALL VISION / PLAYER PITCH FILTER / FIXED DAY CAMERA", (20, 28))
                text(
                    canvas,
                    f"{'BOUNDARY SCREEN' if stage == 'screen' else 'FRESH TIME CHECK'}"
                    f"  |  source {frame / 25:.2f}s",
                    (20, 59),
                    colour=(80, 220, 240),
                )
                for index, arm in enumerate(["ungated-bytetrack", "pitch-bytetrack"]):
                    metrics = report["arms"][arm]
                    y = [87, 647][index]
                    text(
                        canvas,
                        [
                            "BEFORE: unfiltered people + ByteTrack",
                            "AFTER: painted pitch boundary + same ByteTrack",
                        ][index],
                        (20, y),
                    )
                    text(
                        canvas,
                        f"IDF1 {metrics['IDF1'] * 100:.2f}% | HOTA {metrics['HOTA'] * 100:.2f}%"
                        f" | ID switches {metrics['IDSW']} | matched {metrics['CLR_TP']}"
                        f" | unmatched {metrics['CLR_FP']}",
                        (20, y + 28),
                        size=0.62,
                    )
                    for row in batches[index][frame]:
                        original = raw[row["detection_id"]]
                        if any(
                            row[k] != original[k]
                            for k in ["bbox", "confidence", "frame_index", "timestamp_seconds"]
                        ):
                            raise ValueError("Overlay is not an actual source observation")
                        measured += 1
                    canvas[y + 38 : y + 38 + IMAGE_HEIGHT] = panel(image, batches[index][frame])
                text(
                    canvas,
                    "Actual measured boxes only | colours are track IDs, not teams | no ball overlay",
                    (20, 1210),
                    size=0.60,
                )
                text(
                    canvas,
                    "Same validation game; not final/unseen-game accuracy. Pitch polygon is camera-specific.",
                    (20, 1232),
                    size=0.52,
                )
                writer.write(canvas)
    finally:
        capture.release()
        writer.release()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(source),
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    capture = cv2.VideoCapture(str(target))
    count = 0
    try:
        if capture.get(5) != 25 or (capture.get(3), capture.get(4)) != (WIDTH, HEIGHT):
            raise ValueError("Unexpected encoded video format")
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if count in [5, 125, 255, 375]:
                cv2.imwrite(str(OUT / f"encoded-frame-{count}.jpg"), image)
            count += 1
    finally:
        capture.release()
    if count != 500:
        raise ValueError(f"Expected 500 decoded frames, got {count}")
    (OUT / "evidence.json").write_text(
        json.dumps(
            {
                "video_sha256": sha256_file(target),
                "decoded_frames": count,
                "fps": 25,
                "measured_source_observations_checked": measured,
                "source_video_sha256": sha256_file(VIDEO),
                "limits": "Two day validation time windows; no GT overlays or invented positions. "
                "ByteTrack before/after. Experimental C-BIoU is not substituted in the shown output.",
            },
            indent=2,
        )
    )
    print(target, flush=True)


if __name__ == "__main__":
    main()
