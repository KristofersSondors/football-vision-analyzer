"""Application-order parity plus a single threshold-aware C-BIoU association change."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_player_motion_candidates import BASE, LABELS, ROOT, SOURCES, gates, load_batches

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.motion_candidates import MotionCandidateTracker

ARMS = {
    "baseline": None,
    "cbiou-small": False,
    "cbiou-threshold-aware": True,
    "cbiou-recent-first": True,
}


def replay(batches, config, arm):
    if arm == "baseline":
        tracker = ByteTrackAdapter(config.tracking, frame_rate=25)
    else:
        tracker = MotionCandidateTracker(
            config.tracking,
            frame_rate=25,
            gated_assignment=ARMS[arm],
            recency_cascade=arm == "cbiou-recent-first",
        )
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    output = []
    started = time.perf_counter()
    for frame, raw in sorted(batches.items()):
        # Exact order in the normal app, not the earlier gate-first replay.
        nms = class_aware_nms(raw, iou_threshold=config.detector.nms_iou_threshold)
        accepted, _ = gate.partition(nms)
        accepted = [replace(d, field_filter_accepted=True) for d in accepted]
        rows = tracker.update(accepted, timestamp_seconds=frame / 25)
        originals = {d.detection_id: d for d in raw}
        for d in rows:
            original = originals[d.detection_id]
            if any(
                getattr(d, k) != getattr(original, k)
                for k in ("bbox", "confidence", "label", "frame_index", "timestamp_seconds")
            ):
                raise ValueError("Changed measured source observation")
        output.extend(rows)
    return output, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    sources = SOURCES | {
        "exposed-2250": (BASE / "motion-fresh-window-v1/raw-detections.jsonl", 2250)
    }
    plan = {
        "arms": ARMS,
        "order": "NMS then field classification then association, same as app",
        "configuration": config.to_dict(),
        "sources": {
            k: {"path": str(p), "start": start, "sha256": sha256_file(p)}
            for k, (p, start) in sources.items()
        },
        "change": "Mask below-threshold association edges BEFORE maximizing similarity, "
        "with explicit unmatched dummy columns. Add one recent-first versus lost-track "
        "association cascade with unchanged thresholds. No buffer tuning or guard changes.",
        "selection": "Original all-clip IDF1/HOTA/IDSW, 99% matched coverage, 105% unmatched guards; "
        "sum IDF1 gain >=0.01 or summed switches -10%; highest sum IDF1 passes onward.",
        "new_time_confirmation": [750, 1000],
        "limits": "Five exposed training-match excerpts. Application-order controls do not erase "
        "the previous gate-first failure. No neural training or production change.",
    }
    (out / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    gt = np.loadtxt(LABELS, delimiter=",")
    report = {"clips": {}}
    for name, (path, start) in sources.items():
        batches = load_batches(path)
        frames = list(range(start, start + 250))
        if sorted(batches) != frames:
            raise ValueError("Unexpected cached time range")
        truth = {
            f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
            for f in frames
        }
        clip = {}
        for arm in ARMS:
            rows, seconds = replay(batches, config, arm)
            folder = out / name / arm
            folder.mkdir(parents=True)
            (folder / "detections.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
            )
            clip[arm] = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            clip[arm]["association_seconds"] = seconds
            print(
                name,
                arm,
                {k: clip[arm][k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
        for arm in ARMS:
            clip[arm]["gates"] = gates(clip["baseline"], clip[arm])
        report["clips"][name] = clip
    passing = []
    for arm in set(ARMS) - {"baseline"}:
        clips = list(report["clips"].values())
        safe = all(all(c[arm]["gates"].values()) for c in clips)
        gain = sum(c[arm]["IDF1"] - c["baseline"]["IDF1"] for c in clips) >= 0.01
        switches = sum(c[arm]["IDSW"] for c in clips) <= 0.9 * sum(
            c["baseline"]["IDSW"] for c in clips
        )
        if safe and (gain or switches):
            passing.append(arm)
    report["selected_for_new_time_check"] = max(
        sorted(passing),
        key=lambda a: sum(c[a]["IDF1"] for c in report["clips"].values()),
        default=None,
    )
    report["default_changed"] = False
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print("SELECTED FOR NEW TIME CHECK:", report["selected_for_new_time_check"], flush=True)


if __name__ == "__main__":
    main()
