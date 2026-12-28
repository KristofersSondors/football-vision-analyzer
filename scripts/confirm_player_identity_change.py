"""One predeclared, later-segment check of NMS .5 versus .3. Never tune on this check."""

from __future__ import annotations

import argparse
import json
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/identity-confirmation-v1"
VIDEO = Path("data/local/117092.mp4")
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mild-fallback", action="store_true")
    args = parser.parse_args()
    global OUT
    if args.mild_fallback:
        OUT = ROOT / "outputs/player-tracking/identity-confirmation-mild-v1"
    OUT.mkdir(parents=True, exist_ok=False)
    plan = json.loads(
        (ROOT / "outputs/player-tracking/identity-audit-v1/frozen-check-plan.json").read_text()
    )
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    candidate_iou = 0.4 if args.mild_fallback else 0.3
    if args.mild_fallback:
        plan["confirmation_frames"] = [3000, 3250]
    candidate = replace(config.detector, nms_iou_threshold=candidate_iou)
    (OUT / "locked-candidate.json").write_text(
        json.dumps(
            {
                "change": f"person NMS IoU .5 to {candidate_iou} only",
                "detector": asdict(candidate),
                "frames": plan["confirmation_frames"],
                "acceptance": {
                    "IDF1_min_delta": -0.01,
                    "HOTA_min_delta": -0.005,
                    "TP_min_ratio": 0.99,
                    "IDSW_max_delta": 0,
                },
                "limits": "Separate time segment, same previously used publisher-training match. "
                "Not an unseen-game benchmark; no tuning on these identity scores.",
            },
            indent=2,
        )
    )
    imported = json.loads((LABELS.parent / "import-manifest.json").read_text())
    if (
        sha256_file(VIDEO) != imported["video_sha256"]
        or sha256_file(LABELS) != imported["labels_sha256"]
    ):
        raise ValueError("Source or label hash mismatch")
    torch.set_num_threads(4)
    detector = RFDETRDetector(config.detector)
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    trackers = {
        name: ByteTrackAdapter(config.tracking, frame_rate=25) for name in ["baseline", "candidate"]
    }
    rows = {name: [] for name in trackers}
    start, stop = plan["confirmation_frames"]
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        with (OUT / "raw-detections.jsonl").open("x") as raw_file:
            for index in range(start, stop):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not decode frame {index}")
                raw = detector.detect(frame, frame_index=index, timestamp_seconds=index / 25)
                raw_file.write(
                    json.dumps({"frame_index": index, "detections": [d.to_dict() for d in raw]})
                    + "\n"
                )
                accepted, _ = gate.partition(raw)
                for name, tracker in trackers.items():
                    chosen = class_aware_nms(
                        accepted, iou_threshold=0.5 if name == "baseline" else candidate_iou
                    )
                    rows[name].extend(tracker.update(chosen, timestamp_seconds=index / 25))
                if (index - start) % 50 == 0:
                    print(f"Confirmation {index - start}/250 frames", flush=True)
    finally:
        cap.release()
    # Tracking is complete before identities are loaded by the evaluator.
    gt = np.loadtxt(LABELS, delimiter=",")
    truth = {
        frame: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == frame]]
        for frame in range(start, stop)
    }
    results = {}
    for name, data in rows.items():
        target = OUT / name
        target.mkdir()
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in data)
        )
        results[name] = evaluate_identities(
            data,
            truth,
            list(range(start, stop)),
            trackeval_root=ROOT / "outputs/dependencies/TrackEval",
        )
        (target / "evaluation.json").write_text(json.dumps(results[name], indent=2))
    b, c = results["baseline"], results["candidate"]
    results["accepted"] = (
        c["IDF1"] >= b["IDF1"] - 0.01
        and c["HOTA"] >= b["HOTA"] - 0.005
        and c["CLR_TP"] >= b["CLR_TP"] * 0.99
        and c["IDSW"] <= b["IDSW"]
    )
    results["source_sha256"] = imported["video_sha256"]
    results["labels_sha256"] = imported["labels_sha256"]
    results["raw_sha256"] = sha256_file(OUT / "raw-detections.jsonl")
    (OUT / "comparison.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
