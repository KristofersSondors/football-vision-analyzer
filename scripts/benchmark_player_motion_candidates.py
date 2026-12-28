"""Locked, identical-proposal player controls; no training or default promotion."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import box_iou_matrix, evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.motion_candidates import MotionCandidateTracker
from football_vision.tracking.player_observations import (
    BoundaryContinuationTracker,
    OcclusionAwarePlayerNMS,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
VIDEO = Path("data/local/117092.mp4")
SOURCES = {
    "first": (BASE / "recovery-reid-v1/raw-detections.jsonl", 0),
    "later": (BASE / "recovery-reid-confirmation-v2/raw-detections.jsonl", 4500),
    "exposed-5250": (BASE / "tracklet-linking-confirmation-v1/raw-detections.jsonl", 5250),
    "exposed-5750": (BASE / "bidirectional-confirmation-v1/raw-detections.jsonl", 5750),
}
ARMS = {
    "baseline": {},
    "cbiou-zero": {"method": "cbiou", "buffers": [0, 0]},
    "cbiou-small": {"method": "cbiou", "buffers": [0.15, 0.30]},
    "cbiou-paper-buffers": {"method": "cbiou", "buffers": [0.30, 0.50]},
    "cbiou-stricter": {"method": "cbiou", "buffers": [0.15, 0.30], "iou": 0.2},
    "ocsort": {"method": "ocsort"},
    "boundary-continuation": {"boundary": True},
    "occlusion-nms": {"occlusion_nms": True},
    "boundary-and-occlusion": {"boundary": True, "occlusion_nms": True},
}
SECOND_ARMS = {
    "baseline": {},
    "cbiou-tiny": {"method": "cbiou", "buffers": [0.05, 0.10]},
    "cbiou-light": {"method": "cbiou", "buffers": [0.10, 0.20]},
    "cbiou-medium": {"method": "cbiou", "buffers": [0.20, 0.40]},
    "cbiou-wh-zero": {"method": "cbiou", "buffers": [0, 0], "state": "xcycwh"},
    "cbiou-wh-small": {"method": "cbiou", "buffers": [0.15, 0.30], "state": "xcycwh"},
    "cbiou-wh-paper": {"method": "cbiou", "buffers": [0.30, 0.50], "state": "xcycwh"},
}


def load_batches(path: Path) -> dict[int, list[Detection]]:
    batches = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        index = row["frame_index"]
        if index in batches:
            raise ValueError("Duplicate cached frame")
        data = [Detection.from_dict(d) for d in row["detections"]]
        if any(d.frame_index != index or d.track_id is not None for d in data):
            raise ValueError("Cache must contain raw, frame-aligned detector observations")
        batches[index] = [d for d in data if d.label == "player" and d.confidence >= 0.35]
    return batches


def replay(batches, config, arm, *, settings=None):
    settings = ARMS[arm] if settings is None else settings
    tracking = replace(
        config.tracking,
        minimum_iou_threshold=settings.get("iou", 0.08),
        state_representation=settings.get("state", config.tracking.state_representation),
    )
    if settings.get("method"):
        first, second = settings.get("buffers", [0, 0])
        tracker = MotionCandidateTracker(
            tracking,
            frame_rate=25,
            method=settings["method"],
            buffer_first=first,
            buffer_second=second,
        )
    elif settings.get("boundary"):
        tracker = BoundaryContinuationTracker(
            tracking,
            frame_rate=25,
            polygon=config.field_filter.normalized_polygon,
            width=3840,
            height=1906,
        )
    else:
        tracker = ByteTrackAdapter(tracking, frame_rate=25)
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    nms = OcclusionAwarePlayerNMS() if settings.get("occlusion_nms") else None
    result = []
    started = time.perf_counter()
    for frame, raw in sorted(batches.items()):
        accepted, rejected = gate.partition(raw)
        accepted = [replace(d, field_filter_accepted=True) for d in accepted]
        rejected = [replace(d, field_filter_accepted=False) for d in rejected]
        kept = (
            nms.filter(accepted, timestamp_seconds=frame / 25)
            if nms
            else class_aware_nms(accepted, iou_threshold=0.4)
        )
        if settings.get("boundary"):
            kept += class_aware_nms(rejected, iou_threshold=0.4)
        tracked = tracker.update(kept, timestamp_seconds=frame / 25)
        # Every result is an actual source detection; only identity and field tags may differ.
        source = {d.detection_id: d for d in raw}
        for d in tracked:
            original = source[d.detection_id]
            if any(
                getattr(d, k) != getattr(original, k)
                for k in (
                    "bbox",
                    "confidence",
                    "frame_index",
                    "timestamp_seconds",
                    "label",
                )
            ):
                # The legacy adapter round-trips float32 boxes. Cached detector coordinates
                # are exactly representable float32; any unexpected mismatch must fail.
                raise ValueError("A measured observation changed")
        result.extend(tracked)
        if nms:
            nms.observe(tracked, timestamp_seconds=frame / 25)
    return result, {
        "association_seconds": time.perf_counter() - started,
        "frames": len(batches),
        "rescued_overlap_boxes": nms.rescued if nms else 0,
        "off_field_continuations": getattr(tracker, "continuations", 0),
        "detector_time_included": False,
    }


def gates(b, r):
    return {
        "IDF1_nondecreasing": r["IDF1"] >= b["IDF1"] - 1e-12,
        "HOTA_nondecreasing": r["HOTA"] >= b["HOTA"] - 1e-12,
        "IDSW_no_regression": r["IDSW"] <= b["IDSW"],
        "coverage_99pct": r["CLR_TP"] >= b["CLR_TP"] * 0.99,
        "unmatched_people_105pct": r["CLR_FP"] <= b["CLR_FP"] * 1.05,
    }


def match_count(rows, truth):
    boxes = np.asarray([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in rows])
    iou = box_iou_matrix(np.asarray([b for _, b in truth]), boxes)
    a, b = linear_sum_assignment(iou, maximize=True)
    return int(np.sum(iou[a, b] >= 0.5))


def audit_filters(batches, config, truth):
    counts = dict.fromkeys(["raw", "nms_only", "field_only", "field_and_nms"], 0)
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    for frame, raw in batches.items():
        accepted, _ = gate.partition(raw)
        stages = {
            "raw": raw,
            "nms_only": class_aware_nms(raw, iou_threshold=0.4),
            "field_only": accepted,
            "field_and_nms": class_aware_nms(accepted, iou_threshold=0.4),
        }
        for key, rows in stages.items():
            counts[key] += match_count(rows, truth[frame])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "motion-candidates-v1")
    parser.add_argument("--round-two", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    arms = SECOND_ARMS if args.round_two else ARMS
    plan = {
        "sources": {
            k: {"frames": [f, f + 250], "path": str(p), "sha256": sha256_file(p)}
            for k, (p, f) in SOURCES.items()
        },
        "arms": arms,
        "round_two": args.round_two,
        "previous_report_sha256": sha256_file(BASE / "motion-candidates-v3/comparison.json")
        if args.round_two
        else None,
        "round_two_reason": "Development follow-up: no round-one arm passed every clip. "
        "Screen three intermediate buffers and a paired alternate Kalman state. "
        "Gates and reserved time window remain unchanged.",
        "pipeline": config.to_dict(),
        "trackers_version": "2.6.0",
        "labels_sha256": sha256_file(LABELS),
        "source_sha256": {
            p.name: sha256_file(p)
            for p in [
                ROOT / "src/football_vision/tracking/motion_candidates.py",
                ROOT / "src/football_vision/tracking/player_observations.py",
                Path(__file__).resolve(),
            ]
        },
        "selection": "All per-clip gates must pass; aggregate IDF1 gain >=0.01 or IDSW -10%. "
        "Highest summed IDF1 passes to fresh time check. No automatic deployment.",
        "new_temporal_confirmation": [2250, 2500],
        "confirmation_gate": "Same per-clip gates plus IDF1 +0.005 or IDSW -10%",
        "limits": "Four already exposed clips of one publisher training match. Not a final test. "
        "Unmatched people include officials absent from player-only ground truth. "
        "C-BIoU is the installed library implementation, not the original author code. "
        "No ball changes, training, appearance fitting, or source-label writes.",
    }
    (out / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    gt = np.loadtxt(LABELS, delimiter=",")
    report = {"clips": {}}
    for name, (path, start) in SOURCES.items():
        batches = load_batches(path)
        frames = list(range(start, start + 250))
        if sorted(batches) != frames:
            raise ValueError("Unexpected source frame range")
        truth = {
            f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
            for f in frames
        }
        clip = {"filter_audit": audit_filters(batches, config, truth), "arms": {}}
        for arm in arms:
            rows, runtime = replay(batches, config, arm, settings=arms[arm])
            target = out / name / arm
            target.mkdir(parents=True)
            (target / "detections.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
            )
            metrics = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            clip["arms"][arm] = metrics | {"runtime": runtime}
            print(
                name,
                arm,
                {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
        for arm in arms:
            clip["arms"][arm]["gates"] = gates(clip["arms"]["baseline"], clip["arms"][arm])
        report["clips"][name] = clip
        (out / "progress.json").write_text(json.dumps(report, indent=2))
    passing = []
    for arm in set(arms) - {"baseline"}:
        clips = list(report["clips"].values())
        safe = all(all(c["arms"][arm]["gates"].values()) for c in clips)
        gain = sum(c["arms"][arm]["IDF1"] - c["arms"]["baseline"]["IDF1"] for c in clips) >= 0.01
        switches = sum(c["arms"][arm]["IDSW"] for c in clips) <= 0.9 * sum(
            c["arms"]["baseline"]["IDSW"] for c in clips
        )
        if safe and (gain or switches):
            passing.append(arm)
    report["selected_for_confirmation"] = max(
        sorted(passing),
        key=lambda arm: sum(c["arms"][arm]["IDF1"] for c in report["clips"].values()),
        default=None,
    )
    report["default_changed"] = False
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print("SELECTED FOR CONFIRMATION:", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    main()
