"""Render an honest cached-replay comparison; circles are observations, never filled gaps."""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from diagnose_clip_misses import JOB, ROOT

from football_vision.training.integrity import sha256_file


def main():
    report_path = ROOT / "outputs/reports/human-crops-challenger-probe-v2.json"
    report = json.loads(report_path.read_text())
    manifest = json.loads((JOB / "manifest.json").read_text())
    source = Path(manifest["source_video"])
    if sha256_file(source) != manifest["source_sha256"]:
        raise ValueError("Source video changed")
    if sha256_file(JOB / "raw-detections.jsonl") != report["raw_sha256"]:
        raise ValueError("Raw observations changed")
    before = {
        d["frame_index"]: d
        for d in map(json.loads, (JOB / "detections.jsonl").read_text().splitlines())
        if d["label"] == "ball" and d["track_id"] is not None
    }
    after_path = ROOT / "outputs/reports/human-crops-challenger-selected-v2.json"
    after = {d["frame_index"]: d for d in json.loads(after_path.read_text())}
    output = ROOT / "outputs/tracking-experiments/challenger-preview-v1"
    output.mkdir(parents=True, exist_ok=False)
    ffmpeg = Path(
        r"tools/ffmpeg.exe"
    )
    video_path = output / "comparison.mp4"
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x800",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    cap = cv2.VideoCapture(str(source))
    with (output / "render.log").open("wb") as log:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for index in range(250):
                ok, pixels = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                    raise ValueError("Missing or reordered source frame")
                canvas = np.zeros((800, 1280, 3), dtype=np.uint8)
                # Same fixed region for both trackers; no target-following crop.
                x, y, w, h = 850, 430, 1100, 550
                region = cv2.resize(pixels[y : y + h, x : x + w], (640, 320))
                for column, (title, records, colour) in enumerate(
                    (
                        ("BEFORE", before, (80, 180, 255)),
                        ("RECOVERY EXPERIMENT", after, (255, 200, 60)),
                    )
                ):
                    left = column * 640
                    panel = region.copy()
                    detection = records.get(index)
                    state = "No observed ball selected"
                    if detection is not None:
                        b = detection["bbox"]
                        cx, cy = (b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2
                        if x <= cx < x + w and y <= cy < y + h:
                            cv2.circle(
                                panel,
                                (round((cx - x) * 640 / w), round((cy - y) * 320 / h)),
                                9,
                                colour,
                                2,
                            )
                        state = f"Selected detection: {detection['confidence']:.2f} confidence"
                    canvas[140:460, left : left + 640] = panel
                    cv2.putText(canvas, title, (left + 18, 110), 0, 0.65, colour, 1, cv2.LINE_AA)
                    cv2.putText(canvas, state, (left + 18, 500), 0, 0.52, colour, 1, cv2.LINE_AA)
                # Context image unannotated, with zoom rectangle only.
                context = cv2.resize(pixels, (480, 238))
                cv2.rectangle(
                    context,
                    (round(x * 480 / pixels.shape[1]), round(y * 238 / pixels.shape[0])),
                    (
                        round((x + w) * 480 / pixels.shape[1]),
                        round((y + h) * 238 / pixels.shape[0]),
                    ),
                    (180, 180, 180),
                    1,
                )
                canvas[540:778, 400:880] = context
                cv2.putText(
                    canvas,
                    f"Frame {index:03d} | {index / 25:.2f}s | SAME cached detections, only tracking changed",
                    (18, 35),
                    0,
                    0.62,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "Training clip diagnostic. Circles can be wrong; no interpolation. Not deployed.",
                    (18, 65),
                    0,
                    0.58,
                    (190, 190, 190),
                    1,
                    cv2.LINE_AA,
                )
                encoder.stdin.write(canvas.tobytes())
                if index in (190, 201):
                    cv2.imwrite(str(output / f"frame-{index}.jpg"), canvas)
        finally:
            cap.release()
            encoder.stdin.close()
            code = encoder.wait(timeout=60)
        if code:
            raise ValueError("Video encoding failed")
    check = cv2.VideoCapture(str(video_path))
    count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = check.get(cv2.CAP_PROP_FPS)
    check.release()
    if count != 250 or abs(fps - 25) > 0.001:
        raise ValueError("Rendered frame count or rate is incorrect")
    with (output / "manifest.json").open("x") as handle:
        json.dump(
            {
                "source_sha256": manifest["source_sha256"],
                "comparison_report_sha256": sha256_file(report_path),
                "selections_sha256": sha256_file(after_path),
                "video_sha256": sha256_file(video_path),
                "frames": count,
                "fps": fps,
                "synthetic_ball_positions": 0,
                "production_changed": False,
            },
            handle,
            indent=2,
        )
    print(video_path)


if __name__ == "__main__":
    main()
