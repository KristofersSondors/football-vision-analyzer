"""Show both the development regression and later-window gain without GT overlays."""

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
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "recovery-reid-preview-v1"
VIDEO = Path("data/local/117092.mp4")


def records(path):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (
            row["track_id"] is not None
            and row["field_filter_accepted"]
            and row["participant_status"] != "off_field"
        ):
            groups[row["frame_index"]].append(row)
    return groups


def draw(frame, rows, *, width=1280):
    scale = width / frame.shape[1]
    image = cv2.resize(frame, (width, 636), interpolation=cv2.INTER_AREA)
    for row in rows:
        box = row["bbox"]
        x1, y1, x2, y2 = [round(box[k] * scale) for k in ["x1", "y1", "x2", "y2"]]
        # Colour represents this track ID, not a team or a verified player identity.
        rgb = colorsys.hsv_to_rgb((row["track_id"] * 0.61803398875) % 1, 0.65, 1)
        colour = tuple(round(c * 255) for c in reversed(rgb))
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 1, cv2.LINE_AA)
        label = str(row["track_id"])
        cv2.putText(
            image,
            label,
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            colour,
            1,
            cv2.LINE_AA,
        )
    return image


def text(image, message, pos, size=0.65, colour=(233, 239, 239)):
    cv2.putText(image, message, pos, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    segments = [
        (
            "DEVELOPMENT: more switches despite higher overall identity score",
            0,
            BASE / "recovery-reid-strict-v1",
        ),
        (
            "LATER TIME CHECK: higher identity score and fewer switches",
            4500,
            BASE / "recovery-reid-confirmation-v2",
        ),
    ]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is needed for a chat/browser-compatible H.264 video")
    intermediate = OUT / "comparison-source.mp4"
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2560, 820))
    if not writer.isOpened():
        raise RuntimeError("Cannot create comparison preview")
    measured_checks = 0
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        for title, start, folder in segments:
            report = json.loads((folder / "comparison.json").read_text())
            raw = {
                row["detection_id"]: row
                for line in (
                    folder.parent / "recovery-reid-v1" / "raw-detections.jsonl"
                    if start == 0
                    else folder / "raw-detections.jsonl"
                )
                .read_text()
                .splitlines()
                for row in json.loads(line)["detections"]
            }
            batches = [
                records(folder / name / "detections.jsonl")
                for name in ["baseline", "botsort-reid-high"]
            ]
            for batch in batches:
                for rows in batch.values():
                    for row in rows:
                        original = raw[row["detection_id"]]
                        for key in [
                            "bbox",
                            "confidence",
                            "frame_index",
                            "timestamp_seconds",
                            "label",
                        ]:
                            if row[key] != original[key]:
                                raise ValueError(f"Changed measured observation: {key}")
                        measured_checks += 1
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise RuntimeError("Source seek failed")
            for index in range(start, start + 250):
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                    raise RuntimeError(f"Missing/misaligned source frame {index}")
                canvas = np.full((820, 2560, 3), (27, 26, 17), np.uint8)
                text(
                    canvas,
                    "FOOTBALL VISION / LEARNED PLAYER RE-IDENTIFICATION / LOCAL RESEARCH",
                    (25, 32),
                )
                text(canvas, title, (25, 65), colour=(103, 220, 249))
                for col, (name, label) in enumerate(
                    [
                        ("baseline", "CURRENT: ByteTrack"),
                        ("botsort-reid-high", "EXPERIMENT: BoT-SORT + OSNet appearance model"),
                    ]
                ):
                    metric = report[name]
                    text(canvas, label, (col * 1280 + 25, 100), size=0.70)
                    text(
                        canvas,
                        f"IDF1 {100 * metric['IDF1']:.2f}% | HOTA {100 * metric['HOTA']:.2f}%"
                        f" | switches {metric['IDSW']}",
                        (col * 1280 + 25, 130),
                    )
                    canvas[150:786, col * 1280 : (col + 1) * 1280] = draw(
                        frame, batches[col][index]
                    )
                text(
                    canvas,
                    f"Source {index / 25:.2f}s | actual detections only | colours = track IDs, not teams"
                    " | same match; not a final/unseen-game test",
                    (25, 810),
                    size=0.57,
                )
                writer.write(canvas)
                if index == start + 125:
                    cv2.imwrite(str(OUT / f"frame-{start}.jpg"), canvas)
    finally:
        cap.release()
        writer.release()
    target = OUT / "player-tracking-comparison.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(intermediate),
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
    check = cv2.VideoCapture(str(target))
    decoded = 0
    while check.read()[0]:
        decoded += 1
    check.release()
    if decoded != 500:
        raise ValueError(f"Preview has {decoded} frames instead of 500")
    (OUT / "evidence.json").write_text(
        json.dumps(
            {
                "video_sha256": sha256_file(target),
                "decoded_frames": decoded,
                "fps": 25,
                "measured_observations_checked": measured_checks,
                "deployment": "Optional research adapter only; existing selected runtime unchanged.",
                "limits": "Both development regression and later gain shown; no GT boxes used for tracking or drawing.",
            },
            indent=2,
        )
    )
    print(str(target), flush=True)


if __name__ == "__main__":
    main()
