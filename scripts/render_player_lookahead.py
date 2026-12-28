"""Show the measured ten-second development gain with explicit lookahead timing."""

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
BASE = ROOT / "outputs/player-tracking/lookahead-player-fragments-v1"
OUT = BASE / "preview"


def grouped(path):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["track_id"] is not None:
            groups[row["frame_index"]].append(row)
    return groups


def text(image, message, point, size=0.62, colour=(230, 239, 232)):
    cv2.putText(image, message, point, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def draw(image, rows, *, width, height, left=0, top=0, crop_width=None, crop_height=None):
    crop_width = crop_width or image.shape[1]
    crop_height = crop_height or image.shape[0]
    target = cv2.resize(image[top : top + crop_height, left : left + crop_width], (width, height))
    for row in rows:
        box = row["bbox"]
        if (
            box["x2"] < left
            or box["x1"] > left + crop_width
            or box["y2"] < top
            or box["y1"] > top + crop_height
        ):
            continue
        x1, x2 = [round((box[k] - left) * width / crop_width) for k in ["x1", "x2"]]
        y1, y2 = [round((box[k] - top) * height / crop_height) for k in ["y1", "y2"]]
        rgb = colorsys.hsv_to_rgb((row["track_id"] * 0.61803398875) % 1, 0.65, 1)
        colour = tuple(round(c * 255) for c in reversed(rgb))
        cv2.rectangle(target, (x1, y1), (x2, y2), colour, 1, cv2.LINE_AA)
        scale = 0.4 if width / crop_width < 1 else 0.64
        position = (max(0, x1), max(13, y1 - 4))
        cv2.putText(
            target,
            str(row["track_id"]),
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            target,
            str(row["track_id"]),
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            colour,
            1,
            cv2.LINE_AA,
        )
    return target


def main():
    OUT.mkdir(exist_ok=False)
    plan = json.loads((BASE / "locked-plan.json").read_text())
    spec = plan["sources"]["first"]
    report = json.loads((BASE / "screen/comparison.json").read_text())["clips"]["first"]
    audit = json.loads((BASE / "screen/first/audit-1.json").read_text())
    events = [e for e in audit["events"] if e["accepted"]]
    before = grouped(BASE / "screen/first/lookahead-0.jsonl")
    after = grouped(BASE / "screen/first/lookahead-1.jsonl")
    originals = {d["detection_id"]: d for rows in before.values() for d in rows}
    changed = [
        (originals[d["detection_id"]]["track_id"], d["track_id"])
        for rows in after.values()
        for d in rows
        if d["track_id"] != originals[d["detection_id"]]["track_id"]
    ]
    focus = {i for pair in changed for i in pair}
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not focus:
        raise ValueError("Verified changed IDs and local FFmpeg are required")
    intermediate, target = OUT / "source.mp4", OUT / "player-lookahead-comparison.mp4"
    writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1920, 1160))
    if not writer.isOpened():
        raise ValueError("Cannot create lookahead comparison video")
    capture = cv2.VideoCapture(spec["video"])
    capture.set(cv2.CAP_PROP_POS_FRAMES, spec["start"])
    checked, center = 0, (1920, 950)
    try:
        for frame in range(spec["start"], spec["stop"]):
            ok, image = capture.read()
            if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError("Source video frame misaligned")
            for row in after[frame]:
                source = originals[row["detection_id"]]
                if any(
                    row[k] != source[k]
                    for k in ["bbox", "confidence", "frame_index", "timestamp_seconds"]
                ):
                    raise ValueError("Rendered result altered a measured observation")
                checked += 1
            subjects = [d for d in before[frame] if d["track_id"] in focus]
            if subjects:
                center = (
                    float(np.mean([(d["bbox"]["x1"] + d["bbox"]["x2"]) / 2 for d in subjects])),
                    float(np.mean([(d["bbox"]["y1"] + d["bbox"]["y2"]) / 2 for d in subjects])),
                )
            left, top = (
                round(np.clip(center[0] - 240, 0, 3840 - 480)),
                round(np.clip(center[1] - 120, 0, 1906 - 240)),
            )
            canvas = np.full((1160, 1920, 3), (25, 25, 15), np.uint8)
            text(
                canvas,
                "FOOTBALL VISION / FUTURE-FRAME IDENTITY BUFFER / OFFLINE RESEARCH",
                (20, 27),
            )
            text(
                canvas,
                "Development gain shown here; six other excerpts unchanged. Not a general/default upgrade.",
                (20, 55),
                0.56,
                (100, 215, 240),
            )
            for column, (arm, label) in enumerate(
                [("0", "BEFORE: no lookahead"), ("1", "AFTER: up to 1 second of future evidence")]
            ):
                metric = report[arm]
                text(canvas, label, (column * 960 + 15, 82), 0.62)
                text(
                    canvas,
                    f"IDF1 {metric['IDF1'] * 100:.2f}% | HOTA {metric['HOTA'] * 100:.2f}% | switches {metric['IDSW']}",
                    (column * 960 + 15, 106),
                    0.51,
                )
                rows = before[frame] if column == 0 else after[frame]
                canvas[120:596, column * 960 : (column + 1) * 960] = draw(
                    image, rows, width=960, height=476
                )
                text(
                    canvas,
                    "Native-detail view / actual current-frame boxes",
                    (column * 960 + 15, 620),
                    0.55,
                )
                canvas[634:1114, column * 960 : (column + 1) * 960] = draw(
                    image,
                    rows,
                    width=960,
                    height=480,
                    left=left,
                    top=top,
                    crop_width=480,
                    crop_height=240,
                )
            pending = next(
                (e for e in events if e["start_frame"] <= frame <= e["decision_frame"]), None
            )
            message = (
                f"Source {frame / 25:.2f}s | provisional interval; decision uses observations through {pending['decision_frame'] / 25:.2f}s"
                if pending
                else f"Source {frame / 25:.2f}s | measured positions/scores unchanged | colours are tracker IDs, not teams or shirt numbers"
            )
            text(canvas, message, (20, 1141), 0.53)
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
    capture = cv2.VideoCapture(str(target))
    count = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if count in [55, 70, 100, 200]:
                cv2.imwrite(str(OUT / f"encoded-frame-{count}.jpg"), image)
            count += 1
    finally:
        capture.release()
    if count != 250:
        raise ValueError("Expected 250 decoded comparison frames")
    (OUT / "evidence.json").write_text(
        json.dumps(
            {
                "video_sha256": sha256_file(target),
                "decoded_frames": count,
                "fps": 25,
                "measured_observations_checked": checked,
                "source_video_sha256": sha256_file(Path(spec["video"])),
                "source_prediction_sha256": spec["predictions_sha256"],
                "accepted_encounters": events,
                "focus_source_and_result_ids": sorted(focus),
                "limits": "Ten-second reused development excerpt. Result is delayed offline identity reassignment, "
                "not new detections or a real-time demonstration. No GT boxes/identities used for drawing.",
            },
            indent=2,
        )
    )
    print(target, flush=True)


if __name__ == "__main__":
    main()
