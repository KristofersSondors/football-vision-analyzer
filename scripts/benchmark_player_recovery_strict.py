"""Cached development controls: short strong anchors and high-only learned ReID."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.boxmot_reid import LearnedReIDTracker

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "outputs/player-tracking/recovery-reid-v1"
VIDEO = Path("data/local/117092.mp4")
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x0_25_msmt17.pt"


def passes(candidate, baseline):
    return (
        (
            candidate["IDF1"] >= baseline["IDF1"] + 0.01
            or candidate["IDSW"] <= baseline["IDSW"] * 0.9
        )
        and candidate["IDF1"] >= baseline["IDF1"]
        and candidate["HOTA"] >= baseline["HOTA"]
        and candidate["CLR_TP"] >= baseline["CLR_TP"] * 0.99
        and candidate["CLR_FP"] <= baseline["CLR_FP"] * 1.05
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/player-tracking/recovery-reid-strict-v1"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    profiles = {
        "anchor-025-050": (0.25, 0.50, 0.08),
        "anchor-025-070": (0.25, 0.70, 0.08),
        "anchor-030-060": (0.30, 0.60, 0.12),
    }
    raw_path = FIRST / "raw-detections.jsonl"
    cache_sha = sha256_file(raw_path)
    if cache_sha != json.loads((FIRST / "comparison.json").read_text())["raw_sha256"]:
        raise ValueError("The original detector cache has changed")
    (out / "locked-plan.json").write_text(
        json.dumps(
            {
                "development": [0, 250],
                "confirmation": [4500, 4750],
                "baseline_config": config.to_dict(),
                "raw_cache_sha256": cache_sha,
                "strict_profiles": profiles,
                "profile_fields": ["person_floor", "weak_iou", "strong_anchor_seconds"],
                "weak_max_gap_seconds": 0.12,
                "additional_controls": ["botsort-motion-high", "botsort-reid-high"],
                "weights_sha256": sha256_file(WEIGHTS),
                "selection": "IDF1 +0.01 or IDSW -10%; IDF1/HOTA nondecreasing; "
                "matched observations >=99%; unmatched people <=105% of baseline. "
                "Only the best passing development arm enters the untouched later time window.",
                "limits": "Follow-up development after v1 failures, same game; no final-test use.",
            },
            indent=2,
        )
    )
    imported = json.loads((LABELS.parent / "import-manifest.json").read_text())
    if (
        sha256_file(VIDEO) != imported["video_sha256"]
        or sha256_file(LABELS) != imported["labels_sha256"]
    ):
        raise ValueError("Source/label checksum mismatch")
    torch.set_num_threads(4)
    trackers = {"baseline": ByteTrackAdapter(config.tracking, frame_rate=25)}
    for name, (_, overlap, anchor) in profiles.items():
        tracker_config = replace(
            config.tracking,
            minimum_low_confidence_iou=overlap,
            low_confidence_max_gap_seconds=0.12,
            low_confidence_strong_anchor_seconds=anchor,
        )
        trackers[name] = ByteTrackAdapter(tracker_config, frame_rate=25)
    for name, learned in [("botsort-motion-high", False), ("botsort-reid-high", True)]:
        trackers[name] = LearnedReIDTracker(
            dependency_root=ROOT / "outputs/dependencies", weights=WEIGHTS, with_reid=learned
        )
    rows = {name: [] for name in trackers}
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    raw_rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    if [row["frame_index"] for row in raw_rows] != list(range(250)):
        raise ValueError("Cache does not contain the exact development frame sequence")
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        for index, raw_row in enumerate(raw_rows):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing source frame {index}")
            raw = [Detection.from_dict(row) for row in raw_row["detections"]]
            if any(
                d.frame_index != index or abs(d.timestamp_seconds - index / 25) > 1e-8 for d in raw
            ):
                raise ValueError("Cache frame/time mismatch")
            accepted, _ = gate.partition(raw)
            for name, tracker in trackers.items():
                floor = profiles[name][0] if name in profiles else 0.35
                candidates = class_aware_nms(
                    [d for d in accepted if d.confidence >= floor], iou_threshold=0.4
                )
                kwargs = {"frame": frame} if name.startswith("botsort") else {}
                rows[name].extend(
                    tracker.update(candidates, timestamp_seconds=index / 25, **kwargs)
                )
            if index % 50 == 0:
                print(f"Strict recovery and high-only ReID controls {index}/250", flush=True)
    finally:
        cap.release()
    # Annotated identities are read only after all tracking is finished.
    gt = np.loadtxt(LABELS, delimiter=",")
    truth = {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in range(250)
    }
    report = {}
    for name, records in rows.items():
        target = out / name
        target.mkdir()
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in records)
        )
        report[name] = evaluate_identities(
            records, truth, list(range(250)), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        (target / "evaluation.json").write_text(json.dumps(report[name], indent=2))
    passing = []
    for name in trackers.keys() - {"baseline"}:
        report[name]["development_accepted"] = passes(report[name], report["baseline"])
        if report[name]["development_accepted"]:
            passing.append(name)
    report["selected_for_confirmation"] = (
        max(sorted(passing), key=lambda n: report[n]["IDF1"]) if passing else None
    )
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
