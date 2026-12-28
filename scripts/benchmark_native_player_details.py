"""Locked local native-detail screen and MOT comparison; no neural fitting."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from benchmark_day_player_pitch import configuration
from benchmark_player_motion_candidates import gates, load_batches
from benchmark_player_runtime_memory import prepare_observations, run_arm
from inspect_player_detection_errors import match

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection.player_detail import detect_player_details
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "native-player-detail-v1"
THRESHOLDS = {"native-050": 0.5, "native-065": 0.65}


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def config_for(clip):
    return (
        configuration()
        if clip.startswith("day")
        else load_config(ROOT / "configs/player-high-detail-night.json")
    )


def prepare():
    OUT.mkdir(exist_ok=False)
    old = json.loads((BASE / "runtime-memory-v1/locked-plan.json").read_text())
    sources = {
        k: v
        for k, v in old["sources"].items()
        if k in {"first", "exposed-5750", "day-validation-118575"}
    }
    for name, source in sources.items():
        source["raw"] = str(BASE / "runtime-memory-v1" / name / "inputs/raw-detections.jsonl")
        source["raw_sha256"] = sha256_file(Path(source["raw"]))
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": sources,
            "static_every_n_frames": 10,
            "thresholds": THRESHOLDS,
            "search": "At most four actual 512x384 native windows, greedily covering small "
            "accepted person observations; same pretrained RF-DETR small at 896. "
            "No GT, future frames, new weights or forecasts select crops. Patch-truncated boxes "
            "and heights below 18px rejected; confidence retained, full-frame NMS .4 then pitch gate.",
            "static_guards": "Every clip: TP >= baseline, FP <=105% baseline. "
            "Combined matched detections must increase at least 1%. Choose highest total TP passing; "
            "then lower FP, then higher fixed confidence threshold. Static screen is not MOT.",
            "mot_guards": "Every clip: IDF1/HOTA nondecreasing, IDSW no increase, TP >=99%, "
            "FP <=105% vs same-tracker baseline. Combined TP must increase >=1%. "
            "Compare ByteTrack and C-BIoU separately; neither may bypass coverage/false-positive gates.",
            "fresh_if_mot_passes": {"match": "118575", "start": 4250, "stop": 4500},
            "limits": "Training-match excerpts and exposed validation game; final 118577 unopened. "
            "No default changes, no new training labels. No new-ball predictions or ball-weight changes.",
            "configurations": {k: config_for(k).to_dict() for k in sources},
            "source_sha256": {
                str(p.relative_to(ROOT)): sha256_file(p)
                for p in [
                    Path(__file__),
                    ROOT / "src/football_vision/detection/player_detail.py",
                    ROOT / "scripts/inspect_player_detection_errors.py",
                ]
            },
        },
    )


def truth_for(labels, frames):
    data = np.loadtxt(labels, delimiter=",")
    return {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in data[data[:, 0] == f]]
        for f in frames
    }


def proposals(clip, spec, frames, detector, destination, *, reuse=None):
    raw = load_batches(Path(spec["raw"]))
    config = config_for(clip)
    width, height = (4096, 1080) if clip.startswith("day") else (3840, 1906)
    field = PitchRegionFilter(config.field_filter, width=width, height=height)
    reused = {}
    if reuse:
        for line in reuse.read_text().splitlines():
            row = json.loads(line)
            reused[row["frame_index"]] = row
    capture = cv2.VideoCapture(spec["video"])
    if (capture.get(3), capture.get(4), capture.get(5)) != (width, height, 25):
        raise ValueError("Source camera dimensions or timing differ")
    observations, crop_count, seconds = {}, 0, 0.0
    try:
        with (destination / "native-observations.jsonl").open("x") as stream:
            from football_vision.common.schemas import Detection

            for number, frame in enumerate(frames):
                if frame in reused:
                    row = reused[frame]
                    details = [Detection.from_dict(d) for d in row["detections"]]
                    windows = row["windows"]
                else:
                    if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Missing/misaligned source frame")
                    anchors = prepare_observations(raw[frame], config, field_filter=field)
                    started = time.perf_counter()
                    details, windows = detect_player_details(
                        detector, image, anchors, frame_index=frame, timestamp_seconds=frame / 25
                    )
                    seconds += time.perf_counter() - started
                crop_count += len(windows)
                observations[frame] = details
                stream.write(
                    json.dumps(
                        {
                            "frame_index": frame,
                            "windows": windows,
                            "detections": [d.to_dict() for d in details],
                        }
                    )
                    + "\n"
                )
                if number % 50 == 0:
                    print(f"{clip}: native source {number}/{len(frames)}", flush=True)
    finally:
        capture.release()
    return (
        raw,
        observations,
        field,
        config,
        {"crop_count": crop_count, "fresh_crop_inference_seconds": seconds},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "static", "mot"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
        return
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Source changed after locking")
    selected = None
    if args.stage == "mot":
        selected = json.loads((OUT / "static/comparison.json").read_text())["selected"]
        if selected is None:
            raise ValueError("Static screen failed; do not consume dense MOT compute")
    folder = OUT / args.stage
    folder.mkdir(exist_ok=False)
    detector = RFDETRDetector(
        replace(config_for("day").detector, tiled_class_ids=[], threshold=0.35)
    )
    report = {"clips": {}}
    for clip, spec in plan["sources"].items():
        if sha256_file(Path(spec["raw"])) != spec["raw_sha256"]:
            raise ValueError("Original detector cache changed")
        frames = list(range(spec["start"], spec["stop"], 10 if args.stage == "static" else 1))
        destination = folder / clip
        destination.mkdir()
        reuse = OUT / "static" / clip / "native-observations.jsonl" if args.stage == "mot" else None
        raw, detail, field, config, cost = proposals(
            clip, spec, frames, detector, destination, reuse=reuse
        )
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        candidates = {
            "baseline": None,
            **(THRESHOLDS if args.stage == "static" else {selected: THRESHOLDS[selected]}),
        }
        for candidate, threshold in candidates.items():
            batches = {
                f: prepare_observations(
                    raw[f]
                    + ([d for d in detail[f] if d.confidence >= threshold] if threshold else []),
                    config,
                    field_filter=field,
                )
                for f in frames
            }
            if args.stage == "static":
                counts = {"TP": 0, "FP": 0, "FN": 0}
                for frame in frames:
                    matched = len(match([b for _, b in truth[frame]], batches[frame]))
                    counts["TP"] += matched
                    counts["FP"] += len(batches[frame]) - matched
                    counts["FN"] += len(truth[frame]) - matched
                metrics[candidate] = counts
            else:
                for arm in ["bytetrack", "cbiou-small"]:
                    name = f"{candidate}/{arm}"
                    rows, timing = run_arm(batches, {}, config, arm)
                    (destination / f"{candidate}-{arm}.jsonl").write_text(
                        "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
                    )
                    metrics[name] = evaluate_identities(
                        rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
                    )
                    metrics[name]["timing"] = timing
        report["clips"][clip] = {"metrics": metrics, "inference_cost": cost}
        print(clip, metrics, flush=True)
    if args.stage == "static":
        passing = []
        for name in THRESHOLDS:
            values = [c["metrics"] for c in report["clips"].values()]
            safe = all(
                v[name]["TP"] >= v["baseline"]["TP"] and v[name]["FP"] <= 1.05 * v["baseline"]["FP"]
                for v in values
            )
            improved = sum(v[name]["TP"] for v in values) >= 1.01 * sum(
                v["baseline"]["TP"] for v in values
            )
            if safe and improved:
                passing.append(name)
        report["selected"] = max(
            passing,
            key=lambda n: (
                sum(c["metrics"][n]["TP"] for c in report["clips"].values()),
                -sum(c["metrics"][n]["FP"] for c in report["clips"].values()),
                THRESHOLDS[n],
            ),
            default=None,
        )
    else:
        report["passes"] = {}
        for arm in ["bytetrack", "cbiou-small"]:
            values = [c["metrics"] for c in report["clips"].values()]
            checks = [gates(v[f"baseline/{arm}"], v[f"{selected}/{arm}"]) for v in values]
            meaningful = sum(v[f"{selected}/{arm}"]["CLR_TP"] for v in values) >= 1.01 * sum(
                v[f"baseline/{arm}"]["CLR_TP"] for v in values
            )
            report["passes"][arm] = {
                "guards": checks,
                "meaningful_gain": meaningful,
                "passed": meaningful and all(all(c.values()) for c in checks),
            }
    report["default_changed"] = False
    write_json(folder / "comparison.json", report)
    print("SELECTION:", report.get("selected", report.get("passes")), flush=True)


if __name__ == "__main__":
    main()
