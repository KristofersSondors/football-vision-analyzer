"""Render actual baseline/candidate observations, without gap-filled circles."""

import argparse
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from check_native_contact_video import ROOT, SOURCE

from football_vision.common.schemas import Detection
from football_vision.training.dashboard import read_json


def load(path):
    frames = defaultdict(list)
    for line in path.read_text().splitlines():
        d = Detection.from_dict(json.loads(line))
        if d.label == "ball" and d.track_id is not None:
            frames[d.frame_index].append(d)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--baseline-detections", type=Path)
    parser.add_argument("--baseline-label", default="BASELINE")
    parser.add_argument("--candidate-label", default="NATIVE CONTACT RECOVERY - OFFLINE RESEARCH")
    args = parser.parse_args()
    out = args.experiment.resolve()
    report = read_json(out / "report.json")
    baseline_job = Path(read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")["candidate_job"])
    baseline_file = args.baseline_detections or baseline_job / "detections.jsonl"
    streams = [load(baseline_file), load(out / "detections.jsonl")]
    added = set(report["added_frame_indices"])
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or (out / "comparison-browser.mp4").exists():
        raise ValueError("ffmpeg required and output must not already exist")
    capture = cv2.VideoCapture(str(SOURCE))
    fps = capture.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(out / "comparison-native.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 600))
    if not capture.isOpened() or not writer.isOpened():
        raise ValueError("Cannot open video")
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = np.full((600, 1920, 3), (30, 22, 12), np.uint8)
            for branch, stream in enumerate(streams):
                preview = cv2.resize(frame, (960, 540))
                for d in stream[index]:
                    b = d.bbox
                    center = (round((b.x1 + b.x2) / 2 * 960 / frame.shape[1]), round((b.y1 + b.y2) / 2 * 540 / frame.shape[0]))
                    radius = max(7, round(max(b.width * 960 / frame.shape[1], b.height * 540 / frame.shape[0]) / 2) + 3)
                    color = (255, 230, 0) if branch and index in added else (255, 30, 220)
                    cv2.circle(preview, center, radius + 1, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.circle(preview, center, radius, color, 2, cv2.LINE_AA)
                x = branch * 960
                result[40:580, x:x + 960] = preview
                title = args.baseline_label if branch == 0 else args.candidate_label
                cv2.putText(result, title, (x + 12, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 240, 245), 1, cv2.LINE_AA)
                note = "Cyan = extra actual observation | No inferred circles in missing frames" if branch else f"frame {index} | {index / fps:.2f}s"
                cv2.putText(result, note, (x + 12, 594), cv2.FONT_HERSHEY_SIMPLEX, .45, (190, 205, 215), 1, cv2.LINE_AA)
            writer.write(result)
            index += 1
    finally:
        capture.release()
        writer.release()
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(out / "comparison-native.mp4"),
        "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out / "comparison-browser.mp4")], check=True)
    print({"frames": index, "fps": fps, "video": str(out / "comparison-browser.mp4")}, flush=True)


if __name__ == "__main__":
    main()
