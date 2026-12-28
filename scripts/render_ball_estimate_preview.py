"""Create a non-production preview separating observed and estimated ball positions."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from football_vision.tracking.ball_estimates import bounded_ball_estimates
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
DETECTIONS = ROOT / "outputs/validation-jobs-v3/20260904T161447Z-d72fc99b7b/detections.jsonl"
OUT = ROOT / "outputs/training-experiments/partial-contact-100/estimated-ball-preview"


def center(bbox):
    return round((bbox["x1"]+bbox["x2"])/2), round((bbox["y1"]+bbox["y2"])/2)


def draw(frame, row, *, estimated):
    x, y = center(row["bbox"])
    radius = max(11, round(max(row["bbox"]["x2"]-row["bbox"]["x1"],
                               row["bbox"]["y2"]-row["bbox"]["y1"])/2)+5)
    color = (0, 190, 255) if estimated else (255, 0, 220)
    if estimated:
        for start in range(0, 360, 45):
            cv2.ellipse(frame, (x, y), (radius, radius), 0,
                        start, start+24, color, 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, (x, y), radius, color, 2, cv2.LINE_AA)
    label = "ESTIMATED" if estimated else "OBSERVED"
    cv2.putText(frame, label, (x+radius+5, max(22, y-radius-5)),
                cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2, cv2.LINE_AA)


def main() -> None:
    observed = []
    for line in DETECTIONS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["label"] == "ball" and row.get("track_id") is not None:
            observed.append(row)
    capture = cv2.VideoCapture(str(SOURCE))
    if not capture.isOpened():
        raise FileNotFoundError(SOURCE)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    estimates = bounded_ball_estimates(observed, frame_width=width, frame_height=height,
                                       maximum_missing_frames=4,
                                       maximum_speed_pixels_per_frame=80)
    by_observed = {int(row["frame_index"]): row for row in observed}
    by_estimated = {int(row["frame_index"]): row for row in estimates}
    if len(by_observed) != len(observed) or len(by_estimated) != len(estimates):
        raise ValueError("Multiple ball positions on the same frame")
    if set(by_observed) & set(by_estimated):
        raise ValueError("An estimate overlaps a real observation")
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "ball-observed-versus-estimated.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("Cannot open video writer")
    frame_index = 0
    try:
        while True:
            okay, frame = capture.read()
            if not okay:
                break
            frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
            sx, sy = 1280/width, 720/height
            row = by_observed.get(frame_index)
            estimated = False
            if row is None:
                row = by_estimated.get(frame_index)
                estimated = row is not None
            if row is not None:
                scaled = dict(row, bbox={key: value*(sx if key.startswith("x") else sy)
                                         for key, value in row["bbox"].items()})
                draw(frame, scaled, estimated=estimated)
            cv2.rectangle(frame, (0, 0), (620, 39), (15, 20, 27), -1)
            cv2.putText(frame, "SOLID MAGENTA: DETECTED   DASHED AMBER: ESTIMATED",
                        (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()
    if total > 0 and frame_index != total:
        raise RuntimeError(f"Expected {total} frames; decoded {frame_index}")
    _write_json_atomic(OUT / "manifest.json", {
        "status": "experimental_visualization_only",
        "source_video": str(SOURCE.relative_to(ROOT)),
        "source_detections": str(DETECTIONS.relative_to(ROOT)),
        "output_video": str(target.relative_to(ROOT)),
        "frames": frame_index, "observed_frames": len(by_observed),
        "estimated_frames": len(by_estimated),
        "max_missing_frames_between_anchors": 4,
        "estimate_label": "ball_estimate", "observed": False,
        "model_predictions_created": False,
        "training_admitted": False,
        "metric_policy": "Estimates are never counted as observed detections.",
        "warning": "Straight-line interpolation can be wrong during kicks, bounces, camera motion, occlusion, cuts, or active-ball switches. Do not deploy without validation."
    })
    with (OUT / "estimates.jsonl").open("w", encoding="utf-8") as handle:
        for row in estimates:
            handle.write(json.dumps(row, sort_keys=True)+"\n")
    print(json.dumps({"frames": frame_index, "observed": len(by_observed),
                      "estimated": len(by_estimated), "video": str(target)}))


if __name__ == "__main__":
    main()
