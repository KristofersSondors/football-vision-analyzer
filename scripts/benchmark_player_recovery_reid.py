"""Guarded weak observations and actual learned ReID: frozen development comparison."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, replace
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
OUT = ROOT / "outputs/player-tracking/recovery-reid-v1"
VIDEO = Path("data/local/117092.mp4")
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x0_25_msmt17.pt"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    detector_config = replace(config.detector, threshold=0.15, class_thresholds={1: 0.15})
    guarded_config = replace(
        config.tracking, minimum_low_confidence_iou=0.25, low_confidence_max_gap_seconds=0.2
    )
    (OUT / "locked-plan.json").write_text(
        json.dumps(
            {
                "development": [0, 250],
                "confirmation": [4500, 4750],
                "detector": asdict(detector_config),
                "guarded_tracking": asdict(guarded_config),
                "arms": ["baseline", "guarded-low", "botsort-motion", "botsort-reid"],
                "selection": "IDF1 +1 percentage point or IDSW -10%; HOTA nondecreasing; "
                "matched player observations >=99%; unmatched people <=105% of baseline",
                "weights_sha256": sha256_file(WEIGHTS),
                "weights_source": "https://huggingface.co/kaiyangzhou/osnet/tree/a5c5cc037c24235cda3b21085b93ad77c9616224",
                "boxmot_revision": subprocess.check_output(
                    ["git", "-C", str(ROOT / "outputs/dependencies/BoxMOT"), "rev-parse", "HEAD"],
                    text=True,
                ).strip(),
                "limits": "Same-match development; general pedestrian ReID, not football-trained. "
                "BoxMOT AGPL-3.0 is optional research code. No cloud or model fine-tuning.",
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
    detector = RFDETRDetector(detector_config)
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    trackers = {
        "baseline": ByteTrackAdapter(config.tracking, frame_rate=25),
        "guarded-low": ByteTrackAdapter(guarded_config, frame_rate=25),
        "botsort-motion": LearnedReIDTracker(
            dependency_root=ROOT / "outputs/dependencies", weights=WEIGHTS, with_reid=False
        ),
        "botsort-reid": LearnedReIDTracker(
            dependency_root=ROOT / "outputs/dependencies", weights=WEIGHTS, with_reid=True
        ),
    }
    rows = {name: [] for name in trackers}
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        with (OUT / "raw-detections.jsonl").open("x") as raw_file:
            for index in range(250):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Missing video frame {index}")
                raw = detector.detect(frame, frame_index=index, timestamp_seconds=index / 25)
                raw_file.write(
                    json.dumps({"frame_index": index, "detections": [d.to_dict() for d in raw]})
                    + "\n"
                )
                accepted, _ = gate.partition(raw)
                low = class_aware_nms(accepted, iou_threshold=0.4)
                high = class_aware_nms(
                    [d for d in accepted if d.confidence >= 0.35], iou_threshold=0.4
                )
                for name, tracker in trackers.items():
                    candidates = high if name == "baseline" else low
                    kwargs = {"frame": frame} if name.startswith("botsort") else {}
                    rows[name].extend(
                        tracker.update(candidates, timestamp_seconds=index / 25, **kwargs)
                    )
                if index % 50 == 0:
                    print(f"Recovery / learned ReID comparison {index}/250", flush=True)
    finally:
        cap.release()
    # No annotated identity has been used while tracking.
    gt = np.loadtxt(LABELS, delimiter=",")
    truth = {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in range(250)
    }
    report = {}
    for name, records in rows.items():
        target = OUT / name
        target.mkdir()
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in records)
        )
        report[name] = evaluate_identities(
            records, truth, list(range(250)), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        (target / "evaluation.json").write_text(json.dumps(report[name], indent=2))
    b = report["baseline"]
    accepted = []
    for name in list(trackers)[1:]:
        r = report[name]
        passed = (
            (r["IDF1"] >= b["IDF1"] + 0.01 or r["IDSW"] <= b["IDSW"] * 0.9)
            and r["IDF1"] >= b["IDF1"]
            and r["HOTA"] >= b["HOTA"]
            and r["CLR_TP"] >= b["CLR_TP"] * 0.99
            and r["CLR_FP"] <= b["CLR_FP"] * 1.05
        )
        report[name]["development_accepted"] = passed
        if passed:
            accepted.append(name)
    report["selected_for_confirmation"] = (
        max(accepted, key=lambda n: report[n]["IDF1"]) if accepted else None
    )
    report["raw_sha256"] = sha256_file(OUT / "raw-detections.jsonl")
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
