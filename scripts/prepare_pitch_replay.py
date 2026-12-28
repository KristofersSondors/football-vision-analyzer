"""Short CPU preview: manual landmarks plus estimated camera motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.calibration.pitch_map import fit_pitch_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output filename")
    manifest = json.loads((args.job / "manifest.json").read_text())
    landmarks = json.loads(args.landmarks.read_text())
    records = {}
    for line in (args.job / "detections.jsonl").read_text().splitlines():
        record = json.loads(line)
        records.setdefault(record["frame_index"], []).append(record)
    reference = landmarks["reference_frame"]
    fps = manifest["video"]["fps"]
    targets = {f for f in records if reference <= f <= reference + fps * args.seconds}
    matrix = fit_pitch_map(landmarks["image"], landmarks["pitch"])
    cap = cv2.VideoCapture(manifest["video"]["path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, reference)
    previous, points = None, None
    maps, quality = {}, {}
    transform = np.eye(3)
    try:
        for index in range(reference, max(targets) + 1):
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                if points is None or len(points) < 40:
                    break
                moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
                if moved is None or status is None:
                    break
                good = status.ravel() == 1
                if int(good.sum()) < 30:
                    break
                motion, inliers = cv2.findHomography(points[good], moved[good], cv2.RANSAC, 2)
                if motion is None or inliers is None or float(inliers.mean()) < 0.65:
                    break
                transform = motion @ transform
                quality[str(index)] = float(inliers.mean())
            if index in targets:
                maps[str(index)] = (matrix @ np.linalg.inv(transform)).tolist()
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([25, 40, 35]), np.array([95, 255, 255]))
            mask[: int(frame.shape[0] * 0.23)] = 0
            nearest = min(records, key=lambda f: abs(f - index))
            for r in records[nearest]:
                b = r["bbox"]
                cv2.rectangle(
                    mask,
                    (max(0, int(b["x1"]) - 15), max(0, int(b["y1"]) - 15)),
                    (int(b["x2"]) + 15, int(b["y2"]) + 15),
                    0,
                    -1,
                )
            points = cv2.goodFeaturesToTrack(gray, 500, 0.01, 12, mask=mask)
            previous = gray
    finally:
        cap.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "job": args.job.resolve().name,
                "source_sha256": manifest["source_sha256"],
                "landmarks": landmarks,
                "kind": "manual_reference_plus_optical_flow_estimate",
                "limits": "Approximate ground plane. Drift not independently measured. No speed.",
                "maps": maps,
                "motion_inlier_fraction": quality,
            },
            indent=2,
        )
    )
    print(f"Prepared {len(maps)} mapped processed frames", flush=True)


if __name__ == "__main__":
    main()
