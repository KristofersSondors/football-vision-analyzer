"""New time-window check of the selected short-gap identity-linking rule."""

import argparse
import json
import time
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
from football_vision.tracking.bidirectional import consensus_player_aliases, reverse_player_tracks
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "outputs/player-tracking/tracklet-linking-v1"
VIDEO = Path("data/local/117092.mp4")
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--two-pass", action="store_true", help="Check the preselected bidirectional control"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/player-tracking/tracklet-linking-confirmation-v1",
    )
    args = parser.parse_args()
    development = (
        ROOT / "outputs/player-tracking/bidirectional-v1" if args.two_pass else DEVELOPMENT
    )
    dev = json.loads((development / "comparison.json").read_text())
    dev_plan = json.loads((development / "locked-plan.json").read_text())
    selected = dev["selected"]
    if selected is None:
        raise ValueError("No development rule passed")
    link_settings = dev_plan["motion_linking"] if args.two_pass else dev_plan["profiles"][selected]
    link_config = TrackletLinkConfig(**link_settings)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    start, stop = dev_plan["new_temporal_confirmation"]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "locked-plan.json").write_text(
        json.dumps(
            {
                "frames": [start, stop],
                "selected": selected,
                "linking": link_settings,
                "two_pass": args.two_pass,
                "pipeline": config.to_dict(),
                "development_sha256": sha256_file(development / "comparison.json"),
                "source_code_sha256": sha256_file(
                    ROOT / "src/football_vision/tracking/tracklet_linking.py"
                ),
                "acceptance": "IDF1/HOTA/IDSW must not regress; IDF1 +0.005 or IDSW -10%; "
                "all observed boxes, confidence and timestamps must remain exact; no duplicate IDs per frame.",
                "limits": "Fresh temporal check of exposed training match, not unseen-match or final evaluation.",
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
    detector = RFDETRDetector(config.detector)
    tracker = ByteTrackAdapter(config.tracking, frame_rate=25)
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    rows = []
    cap = cv2.VideoCapture(str(VIDEO))
    if cap.get(cv2.CAP_PROP_FPS) != 25 or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        cap.release()
        raise ValueError("Cannot seek expected 25fps video")
    try:
        with (out / "raw-detections.jsonl").open("x") as raw_file:
            for index in range(start, stop):
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                    raise RuntimeError(f"Missing/misaligned frame {index}")
                raw = detector.detect(frame, frame_index=index, timestamp_seconds=index / 25)
                raw_file.write(
                    json.dumps({"frame_index": index, "detections": [d.to_dict() for d in raw]})
                    + "\n"
                )
                accepted, _ = gate.partition(raw)
                rows.extend(
                    tracker.update(
                        class_aware_nms(accepted, iou_threshold=0.4), timestamp_seconds=index / 25
                    )
                )
                if (index - start) % 50 == 0:
                    print(f"Fresh player-linking check {index - start}/{stop - start}", flush=True)
    finally:
        cap.release()
    started = time.perf_counter()
    if args.two_pass:
        reverse = reverse_player_tracks(
            rows, config.tracking, frame_rate=25, frames=list(range(start, stop))
        )
        linked, audit = consensus_player_aliases(
            rows,
            reverse,
            minimum_support=dev_plan["minimum_support"],
            minimum_agreement=dev_plan["minimum_agreement"],
        )
        if selected == "consensus-motion":
            linked, motion_audit = link_player_tracklets(linked, link_config)
            audit["motion_linking"] = motion_audit
        elif selected == "backward":
            linked, audit = reverse, {"mode": "reverse-only"}
    else:
        linked, audit = link_player_tracklets(rows, link_config)
    linking_seconds = time.perf_counter() - started
    for original, final in zip(rows, linked, strict=True):
        if (
            replace(final, track_id=original.track_id, raw_track_id=original.raw_track_id)
            != original
        ):
            raise ValueError("An observation changed beyond its identity alias")
    gt = np.loadtxt(LABELS, delimiter=",")
    truth = {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in range(start, stop)
    }
    report = {}
    for name, records in [("baseline", rows), ("linked", linked)]:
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
    b, r = report["baseline"], report["linked"]
    report["gates"] = {
        "IDF1_nondecreasing": r["IDF1"] >= b["IDF1"],
        "HOTA_nondecreasing": r["HOTA"] >= b["HOTA"],
        "IDSW_no_regression": r["IDSW"] <= b["IDSW"],
        "meaningful_gain": r["IDF1"] >= b["IDF1"] + 0.005 or r["IDSW"] <= b["IDSW"] * 0.9,
        "identical_measurements": len(rows) == len(linked),
    }
    report["accepted"] = all(report["gates"].values())
    report["linking_seconds"] = linking_seconds
    (out / "link-audit.json").write_text(json.dumps(audit, indent=2))
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
