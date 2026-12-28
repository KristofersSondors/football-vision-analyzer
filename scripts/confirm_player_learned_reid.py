"""One-shot later-window check of the preselected high-only learned-ReID arm."""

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
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.boxmot_reid import LearnedReIDTracker

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "outputs/player-tracking/recovery-reid-strict-v1"
VIDEO = Path("data/local/117092.mp4")
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x0_25_msmt17.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/player-tracking/recovery-reid-confirmation-v1",
    )
    args = parser.parse_args()
    report_dev = json.loads((DEVELOPMENT / "comparison.json").read_text())
    if report_dev["selected_for_confirmation"] != "botsort-reid-high":
        raise ValueError("This script only checks the previously selected arm")
    dev_plan = json.loads((DEVELOPMENT / "locked-plan.json").read_text())
    if sha256_file(WEIGHTS) != dev_plan["weights_sha256"]:
        raise ValueError("ReID weights changed after development selection")
    start, stop = dev_plan["confirmation"]
    out = args.output.resolve()
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    # JSON object keys are strings, including class IDs originally held as integers.
    if json.loads(json.dumps(config.to_dict())) != dev_plan["baseline_config"]:
        raise ValueError("Baseline changed after development selection")
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "source": str(VIDEO),
        "frames": [start, stop],
        "selected_candidate": "botsort-reid-high",
        "config": config.to_dict(),
        "development_comparison_sha256": sha256_file(DEVELOPMENT / "comparison.json"),
        "weights_sha256": sha256_file(WEIGHTS),
        "acceptance": {
            "IDF1_gain_or_switch_reduction": "IDF1 >= baseline+0.01 OR IDSW <= baseline*0.9",
            "IDF1": "at least baseline",
            "HOTA": "at least baseline",
            "IDSW": "no higher than baseline",
            "CLR_TP": "at least 99% of baseline",
            "CLR_FP": "at most 105% of baseline",
        },
        "extra_switch_guard_reason": "Development IDF1 improved but switches regressed. "
        "Strengthen the release guard BEFORE looking at the new window, never relax it.",
        "limits": "Different time, same training match; not unseen-game or final thesis testing.",
    }
    (out / "locked-plan.json").write_text(json.dumps(plan, indent=2))
    imported = json.loads((LABELS.parent / "import-manifest.json").read_text())
    if (
        sha256_file(VIDEO) != imported["video_sha256"]
        or sha256_file(LABELS) != imported["labels_sha256"]
    ):
        raise ValueError("Source/label checksum mismatch")
    torch.set_num_threads(4)
    detector = RFDETRDetector(replace(config.detector, threshold=0.15, class_thresholds={1: 0.15}))
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    trackers = {
        "baseline": ByteTrackAdapter(config.tracking, frame_rate=25),
        "botsort-reid-high": LearnedReIDTracker(
            dependency_root=ROOT / "outputs/dependencies", weights=WEIGHTS, with_reid=True
        ),
    }
    rows = {name: [] for name in trackers}
    cap = cv2.VideoCapture(str(VIDEO))
    if cap.get(cv2.CAP_PROP_FPS) != 25 or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        cap.release()
        raise ValueError("Cannot seek the expected 25fps source")
    try:
        with (out / "raw-detections.jsonl").open("x") as raw_file:
            for index in range(start, stop):
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                    raise RuntimeError(f"Source frame read/seek mismatch: {index}")
                raw = detector.detect(frame, frame_index=index, timestamp_seconds=index / 25)
                raw_file.write(
                    json.dumps({"frame_index": index, "detections": [d.to_dict() for d in raw]})
                    + "\n"
                )
                accepted, _ = gate.partition(raw)
                candidates = class_aware_nms(
                    [d for d in accepted if d.confidence >= 0.35], iou_threshold=0.4
                )
                for name, tracker in trackers.items():
                    kwargs = {"frame": frame} if name == "botsort-reid-high" else {}
                    rows[name].extend(
                        tracker.update(candidates, timestamp_seconds=index / 25, **kwargs)
                    )
                if (index - start) % 50 == 0:
                    print(
                        f"Learned ReID later-window check {index - start}/{stop - start}",
                        flush=True,
                    )
    finally:
        cap.release()
    gt = np.loadtxt(LABELS, delimiter=",")
    truth = {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in range(start, stop)
    }
    report = {}
    for name, records in rows.items():
        target = out / name
        target.mkdir()
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in records)
        )
        report[name] = evaluate_identities(
            records,
            truth,
            list(range(start, stop)),
            trackeval_root=ROOT / "outputs/dependencies/TrackEval",
        )
        (target / "evaluation.json").write_text(json.dumps(report[name], indent=2))
    b, r = report["baseline"], report["botsort-reid-high"]
    report["gates"] = {
        "meaningful_identity_gain": r["IDF1"] >= b["IDF1"] + 0.01 or r["IDSW"] <= b["IDSW"] * 0.9,
        "IDF1_nondecreasing": r["IDF1"] >= b["IDF1"],
        "HOTA_nondecreasing": r["HOTA"] >= b["HOTA"],
        "IDSW_no_regression": r["IDSW"] <= b["IDSW"],
        "coverage_preserved": r["CLR_TP"] >= b["CLR_TP"] * 0.99,
        "unmatched_people_guard": r["CLR_FP"] <= b["CLR_FP"] * 1.05,
    }
    report["accepted"] = all(report["gates"].values())
    report["raw_cache_sha256"] = sha256_file(out / "raw-detections.jsonl")
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
