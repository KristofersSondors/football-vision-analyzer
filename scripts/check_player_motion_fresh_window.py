"""Exploratory fresh time check of the closest C-BIoU candidate, NOT automatic promotion."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark_player_motion_candidates import (
    BASE,
    LABELS,
    ROOT,
    VIDEO,
    gates,
    load_batches,
    replay,
)

from football_vision.common.config import load_config
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file


def main():
    out = BASE / "motion-fresh-window-v1"
    out.mkdir(exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    settings = {"method": "cbiou", "buffers": [0.15, 0.30]}
    start, stop = 2250, 2500
    (out / "locked-plan.json").write_text(
        json.dumps(
            {
                "frames": [start, stop],
                "candidate": "cbiou-small",
                "settings": settings,
                "development_passed": False,
                "reason": "Closest near-pass, but later-clip HOTA fell by 0.00153. Fresh exploratory check "
                "does not erase that failure or authorize universal replacement.",
                "development_sha256": sha256_file(BASE / "motion-candidates-v3/comparison.json"),
                "repair_sha256": sha256_file(BASE / "motion-candidate-repairs-v1/comparison.json"),
                "configuration": config.to_dict(),
                "source_sha256": {
                    p.name: sha256_file(p)
                    for p in [
                        Path(__file__).resolve(),
                        ROOT / "src/football_vision/tracking/motion_candidates.py",
                        ROOT / "scripts/benchmark_player_motion_candidates.py",
                    ]
                },
                "acceptance": "Original per-clip gates and IDF1 +0.005 or IDSW -10%; "
                "not eligible for default promotion because screening failed.",
                "limits": "New temporal window of the same heavily exposed training match; not unseen game.",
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
    cap = cv2.VideoCapture(str(VIDEO))
    if cap.get(cv2.CAP_PROP_FPS) != 25 or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        cap.release()
        raise ValueError("Video timing differs from predeclared source")
    try:
        with (out / "raw-detections.jsonl").open("x") as stream:
            for frame in range(start, stop):
                ok, image = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                    raise ValueError("Missing or misaligned source frame")
                raw = detector.detect(image, frame_index=frame, timestamp_seconds=frame / 25)
                stream.write(
                    json.dumps({"frame_index": frame, "detections": [d.to_dict() for d in raw]})
                    + "\n"
                )
                if (frame - start) % 25 == 0:
                    print(f"Fresh player check {frame - start}/{stop - start}", flush=True)
    finally:
        cap.release()
    batches = load_batches(out / "raw-detections.jsonl")
    gt = np.loadtxt(LABELS, delimiter=",")
    frames = list(range(start, stop))
    truth = {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in frames
    }
    report = {}
    for arm, options in [("baseline", {}), ("cbiou-small", settings)]:
        rows, runtime = replay(batches, config, arm, settings=options)
        target = out / arm
        target.mkdir()
        (target / "detections.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
        )
        report[arm] = evaluate_identities(
            rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
        )
        report[arm]["runtime"] = runtime
    b, c = report["baseline"], report["cbiou-small"]
    report["gates"] = gates(b, c) | {
        "meaningful_gain": c["IDF1"] >= b["IDF1"] + 0.005 or c["IDSW"] <= b["IDSW"] * 0.9,
    }
    report["fresh_window_gates_passed"] = all(report["gates"].values())
    report["default_changed"] = False
    report["eligible_for_universal_promotion"] = False
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
