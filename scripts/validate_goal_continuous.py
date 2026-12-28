"""Matched, resumable continuous-video check of frozen offline recovery v1.

No training, label export, or production promotion. All inference passes are
cached with source/checkpoint hashes; both tracking branches use identical gates.
"""

import gc
import json
import sys
import time

import cv2
import numpy as np
import torch
from evaluate_ball_detector import _evaluation_detector_config
from probe_goal_agreement import OUT, ROOT, load

from football_vision.calibration import DynamicPitchRegionFilter, PitchColorProfile
from football_vision.common.config import FieldFilterConfig, load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import create_detector
from football_vision.detection.confirmed_recovery import confirmed_ball_recovery
from football_vision.tracking import BallTracker
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

DEST = OUT / "continuous-frozen-v1"
BASE = ROOT / "models/checkpoints/rfdetr-small-infactory-reviewed-160-v1/checkpoint_best_total.pth"
FOCUSED = ROOT / "models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth"
OLDER = ROOT / "models/checkpoints/rfdetr-small-hf-clip-group-v1/checkpoint_best_total.pth"
VIDEOS = ["france-v-usa-unseen-109m48s-20s.mp4", "chelsea-v-man-utd-wide-74m48s-28s.mp4"]
SECONDS = 10


def frames(video):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        for index in range(round(fps * SECONDS)):
            ok, frame = cap.read()
            if not ok:
                break
            yield index, frame, fps
    finally:
        cap.release()


def inference(name, checkpoint, resolution, tiled=False):
    config, _ = _evaluation_detector_config(
        ROOT
        / (
            "configs/ball-resolution-probe-tiled-896.json"
            if tiled
            else "configs/ball-hf-full-1280-experimental.json"
        ),
        checkpoint_override=checkpoint,
        resolution=resolution,
        inference_floor=0.05,
    )
    checkpoint_hash = sha256_file(checkpoint)
    detector = None
    try:
        for filename in VIDEOS:
            video = ROOT / "data/samples" / filename
            folder = DEST / video.stem
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / f"{name}.predictions.json"
            metadata = folder / f"{name}.manifest.json"
            expected = {
                "source_sha256": sha256_file(video),
                "checkpoint_sha256": checkpoint_hash,
                "resolution": resolution,
                "tiled": tiled,
                "seconds": SECONDS,
                "detector_config": config.to_dict() if hasattr(config, "to_dict") else repr(config),
            }
            if (
                output.exists()
                and metadata.exists()
                and json.loads(metadata.read_text()) == expected
            ):
                print(f"Reusing verified cache: {name} {video.stem}", flush=True)
                continue
            if output.exists():
                raise ValueError(f"Unverified existing predictions: {output}")
            if detector is None:
                detector = create_detector(config)
            predictions = []
            start = time.monotonic()
            for index, frame, fps in frames(video):
                for d in detector.detect(frame, frame_index=index, timestamp_seconds=index / fps):
                    b = d.bbox
                    predictions.append(
                        {
                            "image_id": index,
                            "category_id": 1,
                            "score": d.confidence,
                            "bbox": [b.x1, b.y1, b.width, b.height],
                        }
                    )
                if index % 30 == 0:
                    progress = {
                        "stage": name,
                        "video": video.stem,
                        "frames": index + 1,
                        "elapsed_seconds": round(time.monotonic() - start, 1),
                    }
                    _write_json_atomic(DEST / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
            _write_json_atomic(output, predictions)
            _write_json_atomic(metadata, expected)
    finally:
        del detector
        gc.collect()
        torch.cuda.empty_cache()


def geometry(video, zoom):
    histogram = np.zeros(180)
    for index, px, fps in frames(video):
        if index % max(1, round(fps * SECONDS / 12)):
            continue
        hsv = cv2.cvtColor(cv2.resize(px, (480, 270)), cv2.COLOR_BGR2HSV)
        mask = (
            (hsv[:, :, 0] >= 25)
            & (hsv[:, :, 0] <= 95)
            & (hsv[:, :, 1] >= 35)
            & (hsv[:, :, 2] >= 25)
        )
        counts = np.bincount(hsv[:, :, 0][mask], minlength=180).astype(float)
        if counts.sum():
            histogram += counts / counts.sum()
    center = int(np.argmax(np.convolve(histogram, np.ones(9) / 9, mode="same")))
    profile = PitchColorProfile(
        center, max(0, center - 10), min(179, center + 10), 45, 50, 12, 12, 0
    )
    allowed, indices, cuts = {}, [], set()
    previous = None
    for index, px, fps in frames(video):
        if index == 0:
            field = DynamicPitchRegionFilter(
                FieldFilterConfig(
                    enabled=True,
                    strategy="automatic",
                    include_uncertain=True,
                    hold_last_seconds=0,
                    near_touchline_ball_gate_enabled=True,
                ),
                profile,
                width=px.shape[1],
                height=px.shape[0],
                fps=fps,
            )
        small = cv2.resize(px, (64, 36)).astype(float)
        if previous is not None and np.abs(small - previous).mean() >= 48:
            cuts.add(index)
        previous = small
        detections = []
        for idx, p in enumerate(zoom[index]):
            x, y, w, h = p["bbox"]
            detections.append(
                Detection(
                    str(idx),
                    index,
                    index / fps,
                    "ball",
                    p["score"],
                    BoundingBox(x, y, x + w, y + h),
                )
            )
        field.reset()
        accepted, _ = field.partition(detections, frame=px)
        allowed[index] = {tuple(zoom[index][int(d.detection_id)]["bbox"]) for d in accepted}
        indices.append(index)
    return allowed, indices, cuts


def render(video, folder, streams, cuts, panel_names=None):
    config = load_config(ROOT / "configs/ball-hf-full-1280-experimental.json").ball_tracking
    maps = [{}, {}]
    for target, predictions in zip(maps, streams):
        for p in predictions:
            target.setdefault(p["image_id"], []).append(p)
    traces = [[], []]
    tracked_predictions = [[], []]
    summary = [
        {"observed_frames": 0, "largest_jump_pixels": 0},
        {"observed_frames": 0, "largest_jump_pixels": 0},
    ]
    writer = None
    for index, px, fps in frames(video):
        if writer is None:
            trackers = [
                BallTracker(config, frame_width=px.shape[1], frame_height=px.shape[0])
                for _ in range(2)
            ]
            writer = cv2.VideoWriter(
                str(folder / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 400)
            )
            if not writer.isOpened():
                raise RuntimeError("Cannot create video comparison")
        panels = []
        for side in range(2):
            if index in cuts:
                trackers[side].reset()
                traces[side].clear()
            ds = []
            for j, p in enumerate(maps[side].get(index, [])):
                x, y, w, h = p["bbox"]
                ds.append(
                    Detection(
                        f"{index}-{j}",
                        index,
                        index / fps,
                        "ball",
                        p["score"],
                        BoundingBox(x, y, x + w, y + h),
                    )
                )
            tracked = trackers[side].update(ds, timestamp_seconds=index / fps)
            panel = cv2.resize(px, (640, 360))
            if tracked:
                # Tracker API returns a list of observations; never draw extrapolation.
                for d in tracked:
                    b = d.bbox
                    tracked_predictions[side].append(
                        {
                            "image_id": index,
                            "category_id": 1,
                            "score": d.confidence,
                            "bbox": [b.x1, b.y1, b.width, b.height],
                        }
                    )
                    center = ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)
                    if traces[side] and index - traces[side][-1][0] == 1:
                        distance = float(np.linalg.norm(np.array(center) - traces[side][-1][1]))
                        summary[side]["largest_jump_pixels"] = max(
                            summary[side]["largest_jump_pixels"], distance
                        )
                    traces[side].append((index, center))
                    cv2.circle(
                        panel,
                        (
                            round(center[0] * 640 / px.shape[1]),
                            round(center[1] * 360 / px.shape[0]),
                        ),
                        8,
                        (255, 40, 230),
                        2,
                    )
                summary[side]["observed_frames"] += 1
            traces[side] = [p for p in traces[side] if index - p[0] <= 5]
            # Broken trails for gaps; no line between disconnected observations.
            for a, b in zip(traces[side], traces[side][1:]):
                if b[0] - a[0] == 1:
                    cv2.line(
                        panel,
                        tuple(
                            round(v * s)
                            for v, s in zip(a[1], (640 / px.shape[1], 360 / px.shape[0]))
                        ),
                        tuple(
                            round(v * s)
                            for v, s in zip(b[1], (640 / px.shape[1], 360 / px.shape[0]))
                        ),
                        (255, 40, 230),
                        1,
                    )
            panel = cv2.copyMakeBorder(panel, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 20, 12))
            cv2.putText(
                panel,
                (
                    panel_names[side]
                    if panel_names
                    else ("BASELINE" if side == 0 else "EXPERIMENTAL CONFIRMED RECOVERY")
                )
                + f"  {index / fps:.2f}s",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            panels.append(panel)
        writer.write(np.hstack(panels))
    if writer:
        writer.release()
    for name, predictions in zip(["baseline", "candidate"], tracked_predictions):
        _write_json_atomic(folder / f"{name}.tracks.json", predictions)
    return summary


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    passes = [
        ("primary", BASE, 896, False),
        ("zoom", FOCUSED, 896, True),
        ("full", FOCUSED, 1280, False),
        ("independent", OLDER, 896, False),
    ]
    if "--render-only" not in sys.argv:
        for args in passes:
            inference(*args)
    results = {}
    for filename in VIDEOS:
        video = ROOT / "data/samples" / filename
        folder = DEST / video.stem
        primary, zoom, full, independent = [
            load(folder / f"{name}.predictions.json")
            for name in ["primary", "zoom", "full", "independent"]
        ]
        allowed, indices, cuts = geometry(video, zoom)
        recovered = confirmed_ball_recovery(
            primary, zoom, full, independent, allowed, frame_indices=indices, cut_frames=cuts
        )
        baseline = [p for ps in primary.values() for p in ps if p["score"] >= 0.5]
        _write_json_atomic(folder / "recovered.predictions.json", recovered)
        results[video.stem] = {
            "frames": len(indices),
            "source_sha256": sha256_file(video),
            "cuts": sorted(cuts),
            "baseline_observations": len(baseline),
            "candidate_observations": len(recovered),
            "tracking": render(video, folder, [baseline, recovered], cuts),
        }
    _write_json_atomic(
        DEST / "report.json",
        {
            "development_only": True,
            "production_changed": False,
            "training_changed": False,
            "results": results,
        },
    )
    _write_json_atomic(DEST / "progress.json", {"stage": "completed", "results": results})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
