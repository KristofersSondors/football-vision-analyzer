"""Fixed-camera day pitch screen, calibrated from paint before reading scores."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from benchmark_player_motion_candidates import load_batches
from benchmark_player_runtime_memory import prepare_observations, run_arm

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/day-pitch-calibration-v1"
CORPUS = ROOT / "data/external/player-identities/soccertrack-multimatch-v1/118575"
INPUTS = ROOT / "outputs/player-tracking/runtime-memory-v1/day-validation-118575/inputs"
# Painted boundary traced on source frame 1500, without loading player annotations.
# Fixed original panorama only: points follow curved paint, not a planar rectangle.
POLYGON = [
    [0.025, 0.550],
    [0.063, 0.475],
    [0.114, 0.383],
    [0.183, 0.296],
    [0.252, 0.226],
    [0.322, 0.177],
    [0.400, 0.149],
    [0.500, 0.140],
    [0.600, 0.151],
    [0.690, 0.179],
    [0.757, 0.228],
    [0.819, 0.291],
    [0.880, 0.371],
    [0.928, 0.452],
    [0.963, 0.511],
    [0.900, 0.551],
    [0.800, 0.592],
    [0.700, 0.627],
    [0.600, 0.650],
    [0.500, 0.662],
    [0.400, 0.659],
    [0.300, 0.646],
    [0.200, 0.622],
    [0.100, 0.587],
]


def configuration():
    original = load_config(ROOT / "configs/player-high-detail-night.json")
    return replace(
        original,
        field_filter=replace(original.field_filter, normalized_polygon=POLYGON),
    )


def prepare():
    config = configuration()
    image_path = OUT / "source-frame-1500.jpg"
    plan = {
        "video": str(CORPUS / "118575.mp4"),
        "labels": str(CORPUS / "118575.txt"),
        "calibration": "Manual painted boundary on frame 1500; no GT positions used",
        "image_sha256": sha256_file(image_path),
        "polygon": POLYGON,
        "field_filter": config.to_dict()["field_filter"],
        "screen": [1500, 1750],
        "fresh_time_if_screen_passes": [3250, 3500],
        "arms": ["bytetrack", "cbiou-small"],
        "guards": "Compared with same tracker without gate: IDF1/HOTA nondecreasing, "
        "IDSW no increase, matched player observations >=99%, unmatched observations lower. "
        "C-BIoU with gate must also pass these guards vs gated ByteTrack to be preferred.",
        "order": "Detector -> NMS .4 -> fixed footpoint polygon with 12px uncertain band kept -> tracker",
        "limits": "Same validation match and fixed panorama. Not automatic calibration, not final "
        "test, not planar pitch projection. Officials missing from GT contribute to unmatched counts. "
        "No detector fitting, final reserve 118577 unopened, no default promotion.",
        "script_sha256": sha256_file(Path(__file__)),
    }
    with (OUT / "locked-plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
    image = cv2.imread(str(image_path))
    if image is None or image.shape[:2] != (1080, 4096):
        raise ValueError("Expected native calibration source image")
    pixels = np.asarray([[x * 4096, y * 1080] for x, y in POLYGON], np.int32)
    cv2.polylines(image, [pixels], True, (255, 40, 255), 3, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "boundary-overlay.jpg"), image)


def guards(baseline, candidate):
    return {
        "IDF1_nondecreasing": candidate["IDF1"] >= baseline["IDF1"] - 1e-12,
        "HOTA_nondecreasing": candidate["HOTA"] >= baseline["HOTA"] - 1e-12,
        "IDSW_no_regression": candidate["IDSW"] <= baseline["IDSW"],
        "coverage_99pct": candidate["CLR_TP"] >= baseline["CLR_TP"] * 0.99,
        "unmatched_people_reduced": candidate["CLR_FP"] < baseline["CLR_FP"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen", "confirm"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
        return
    plan = json.loads((OUT / "locked-plan.json").read_text())
    config = configuration()
    if plan["polygon"] != POLYGON or plan["script_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("Frozen plan differs from source")
    if args.stage == "confirm":
        screen = json.loads((OUT / "screen/comparison.json").read_text())
        if not screen["field_screen_passed"]:
            raise ValueError("Cannot consume confirmation after failed field screen")
    target = OUT / args.stage
    target.mkdir(exist_ok=False)
    start, stop = plan["screen" if args.stage == "screen" else "fresh_time_if_screen_passes"]
    if args.stage == "screen":
        raw_batches = load_batches(INPUTS / "raw-detections.jsonl")
    else:
        detector = RFDETRDetector(config.detector)
        capture = cv2.VideoCapture(str(CORPUS / "118575.mp4"))
        if (capture.get(3), capture.get(4), capture.get(5)) != (4096, 1080, 25):
            raise ValueError("Unexpected day camera dimensions/timing")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        raw_batches = {}
        try:
            with (target / "raw-detections.jsonl").open("x") as stream:
                for frame in range(start, stop):
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Missing/misaligned source frame")
                    batch = detector.detect(image, frame_index=frame, timestamp_seconds=frame / 25)
                    raw_batches[frame] = batch
                    stream.write(
                        json.dumps(
                            {"frame_index": frame, "detections": [d.to_dict() for d in batch]}
                        )
                        + "\n"
                    )
                    if (frame - start) % 50 == 0:
                        print(f"Fresh day source frame {frame - start}/250", flush=True)
        finally:
            capture.release()
    frames = list(range(start, stop))
    if sorted(raw_batches) != frames:
        raise ValueError("Raw proposals do not match declared window")
    gt = np.loadtxt(CORPUS / "118575.txt", delimiter=",")
    truth = {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in frames
    }
    field = PitchRegionFilter(config.field_filter, width=4096, height=1080)
    results = {}
    for gate_name, gate in [("ungated", None), ("pitch", field)]:
        batches = {
            f: prepare_observations(raw_batches[f], config, field_filter=gate) for f in frames
        }
        for arm in plan["arms"]:
            name = f"{gate_name}-{arm}"
            rows, runtime = run_arm(batches, {}, config, arm)
            (target / f"{name}.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
            )
            metrics = evaluate_identities(
                rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            metrics["runtime"] = runtime
            results[name] = metrics
            print(
                name,
                {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
    checks = {
        arm: guards(results[f"ungated-{arm}"], results[f"pitch-{arm}"]) for arm in plan["arms"]
    }
    report = {
        "frames": frames,
        "arms": results,
        "field_guards": checks,
        "field_screen_passed": all(all(g.values()) for g in checks.values()),
        "cbiou_vs_gated_bytetrack": guards(
            results["pitch-bytetrack"], results["pitch-cbiou-small"]
        ),
        "runtime_default_changed": False,
        "locked_plan_sha256": sha256_file(OUT / "locked-plan.json"),
        "raw_sha256": sha256_file(
            INPUTS / "raw-detections.jsonl"
            if args.stage == "screen"
            else target / "raw-detections.jsonl"
        ),
        "labels_sha256": sha256_file(CORPUS / "118575.txt"),
    }
    (target / "comparison.json").write_text(json.dumps(report, indent=2))
    print("FIELD GUARDS:", checks, flush=True)


if __name__ == "__main__":
    main()
