"""Inspect low-confidence ball predictions without changing labels or production settings."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.ingestion import probe_video
from football_vision.training.integrity import sha256_file


def parse_frames(value, frame_count):
    frames = [int(item) for item in value.split(",")]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("Frames must be nonempty and unique")
    if any(f < 0 or f >= frame_count for f in frames):
        raise ValueError("Requested frame outside video")
    return sorted(frames)


def candidate_sheet(frame, detections, accepted_ids, limit=20):
    # The display is capped, but every prediction is retained in JSON.
    candidates = sorted(
        detections, key=lambda d: (d.detection_id not in accepted_ids, -d.confidence)
    )[:limit]
    tiles = []
    h, w = frame.shape[:2]
    for d in candidates:
        x = round((d.bbox.x1 + d.bbox.x2) / 2)
        y = round((d.bbox.y1 + d.bbox.y2) / 2)
        radius = max(48, round(max(d.bbox.x2 - d.bbox.x1, d.bbox.y2 - d.bbox.y1)))
        left, top = max(0, x - radius), max(0, y - radius)
        right, bottom = min(w, x + radius), min(h, y + radius)
        crop = frame[top:bottom, left:right]
        tile = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_NEAREST)
        # Box is shown only on the candidate sheet, not written as a human label.
        sx, sy = 240 / (right - left), 240 / (bottom - top)
        cv2.rectangle(
            tile,
            (round((d.bbox.x1 - left) * sx), round((d.bbox.y1 - top) * sy)),
            (round((d.bbox.x2 - left) * sx), round((d.bbox.y2 - top) * sy)),
            (0, 200, 255),
            1,
        )
        tile = cv2.copyMakeBorder(tile, 55, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(
            tile,
            f"{x},{y} confidence {d.confidence:.2f}",
            (5, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            tile,
            "ON PITCH" if d.detection_id in accepted_ids else "OUTSIDE PITCH",
            (5, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
        )
        tiles.append(tile)
    if not tiles:
        return np.zeros((295, 240, 3), dtype=np.uint8)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument(
        "--tile-grid", type=int, help="Override rows and columns for a scale experiment"
    )
    parser.add_argument(
        "--tile-overlap", type=float, help="Override overlap, measured against full frame"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("Threshold must be between zero and one")
    metadata = probe_video(args.video)
    indices = parse_frames(args.frames, metadata.frame_count)
    config = load_config(args.config)
    if config.ball_detector is None:
        raise ValueError("A separate ball detector is required")
    if not config.field_filter.enabled or config.field_filter.strategy != "manual":
        raise ValueError("This probe requires a manually bounded fixed-camera sample")
    detector_config = replace(
        config.ball_detector,
        threshold=args.threshold,
        class_thresholds={k: args.threshold for k in config.ball_detector.class_map},
    )
    if args.tile_grid is not None:
        detector_config = replace(
            detector_config, tile_rows=args.tile_grid, tile_columns=args.tile_grid
        )
    if args.tile_overlap is not None:
        detector_config = replace(detector_config, tile_overlap_ratio=args.tile_overlap)
    args.output.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "running",
        "purpose": "unverified diagnostic candidates, NOT training labels",
        "source_video": str(args.video.resolve()),
        "source_sha256": sha256_file(args.video),
        "config": config.to_dict(),
        "inference_threshold": args.threshold,
        "effective_detector": replace(config, ball_detector=detector_config).to_dict()[
            "ball_detector"
        ],
        "checkpoint_sha256": sha256_file(Path(detector_config.checkpoint_path)),
        "script_sha256": sha256_file(Path(__file__)),
        "requested_frames": indices,
        "frames": [],
    }
    capture = None
    started = time.perf_counter()
    try:
        detector = RFDETRDetector(detector_config)
        pitch = PitchRegionFilter(config.field_filter, width=metadata.width, height=metadata.height)
        capture = cv2.VideoCapture(str(args.video))
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}")
            inference_started = time.perf_counter()
            raw = detector.detect(frame, frame_index=index, timestamp_seconds=index / metadata.fps)
            inference_seconds = time.perf_counter() - inference_started
            detections = class_aware_nms(raw, iou_threshold=detector_config.nms_iou_threshold)
            accepted, _ = pitch.partition(detections)
            ids = {d.detection_id for d in accepted}
            state["frames"].append(
                {
                    "frame_index": index,
                    "inference_seconds": inference_seconds,
                    "raw_predictions": [d.to_dict() for d in raw],
                    "predictions": [d.to_dict() for d in detections],
                    "pitch_accepted_ids": sorted(ids),
                }
            )
            for name, pixels in (
                (f"frame-{index}.jpg", frame),
                (f"candidates-{index}.jpg", candidate_sheet(frame, detections, ids)),
            ):
                if not cv2.imwrite(str(args.output / name), pixels):
                    raise RuntimeError(f"Cannot save {name}")
            print(f"Frame {index}: {len(detections)} candidates, {len(ids)} on pitch", flush=True)
        state["status"] = "succeeded"
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        state["elapsed_seconds"] = time.perf_counter() - started
        if capture is not None:
            capture.release()
        (args.output / "manifest.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
