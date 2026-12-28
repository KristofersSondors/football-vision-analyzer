"""Render the measured player candidates; preserve original jobs and ball records."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.pipeline import sha256_file
from football_vision.reporting import draw_detections

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/deliverables-v1"


def render(job, target, *, reference=None):
    manifest = json.loads((job / "manifest.json").read_text())
    frames = defaultdict(list)
    for line in (job / "detections.jsonl").read_text().splitlines():
        d = Detection.from_dict(json.loads(line))
        frames[d.frame_index].append(d)
    cap = cv2.VideoCapture(manifest["video"]["path"])
    intermediate = target.with_suffix(".mp4v.mp4")
    width, height = 1280, round(manifest["video"]["height"] * 1280 / manifest["video"]["width"])
    height += height % 2
    writer = cv2.VideoWriter(
        str(intermediate),
        cv2.VideoWriter_fourcc(*"mp4v"),
        manifest["video"]["fps"],
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create player preview")
    try:
        for index in range(max(frames) + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing frame {index}")
            visible = [
                d
                for d in frames[index]
                if d.track_id is not None
                and d.field_filter_accepted
                and d.participant_status != "off_field"
            ]
            drawn = draw_detections(frame, visible, show_confidence=False)
            drawn = cv2.resize(drawn, (width, height), interpolation=cv2.INTER_AREA)
            cv2.rectangle(drawn, (0, 0), (width, 36), (25, 40, 48), -1)
            cv2.putText(
                drawn,
                f"PLAYER TRACKING DEVELOPMENT PREVIEW | {index / 25:.2f}s",
                (14, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (240, 245, 245),
                1,
                cv2.LINE_AA,
            )
            writer.write(drawn)
            if index == 149:
                cv2.imwrite(str(target.with_suffix(".jpg")), drawn)
    finally:
        writer.release()
        cap.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is required to create a browser-compatible video")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(intermediate),
            "-c:v",
            "libx264",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    selected = OUT / "night-selected-job"
    selected.mkdir()
    source = ROOT / "outputs/player-tracking/night-association-variants-v1/standard-nms"
    state = json.loads((source / "manifest.json").read_text())
    shutil.copy2(source / "detections.jsonl", selected / "detections.jsonl")
    shutil.copy2(source / "evaluation.json", selected / "evaluation.json")
    state["job_id"] = selected.name
    state["configuration"] = load_config(ROOT / "configs/player-high-detail-night.json").to_dict()
    state["configuration"]["tracker_runtime_name"] = "bytetrack-2.6.0"
    state["outputs"] = {"detections": str(selected / "detections.jsonl")}
    state["source_candidate"] = str(source)
    state["source_candidate_sha256"] = sha256_file(source / "detections.jsonl")
    state["warnings"] = [
        (
            "Fixed, match-specific pitch boundary. Teams/roles not assigned. "
            "Development excerpt only; identity switches remain."
        )
    ]
    (selected / "manifest.json").write_text(json.dumps(state, indent=2))
    render(selected, OUT / "night-player-tracking.mp4")
    render(
        ROOT / "outputs/player-tracking/highview-appearance-v6",
        OUT / "highview-player-tracking.mp4",
    )
    print(str(OUT), flush=True)


if __name__ == "__main__":
    main()
