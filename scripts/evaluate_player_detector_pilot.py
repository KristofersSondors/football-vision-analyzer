"""Fixed-final player-detector evaluation with the selected pitch/ByteTrack controls."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import cv2
from benchmark_day_player_pitch import configuration
from benchmark_native_player_details import config_for, truth_for, write_json
from benchmark_player_motion_candidates import gates, load_batches
from benchmark_player_runtime_memory import prepare_observations, run_arm
from convert_rfdetr_checkpoint import convert_checkpoint
from inspect_player_detection_errors import match
from pilot_football_player_detector import ROOT

from football_vision.calibration import PitchRegionFilter
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

BASE = ROOT / "outputs/player-tracking"
TRAIN = BASE / "player-detector-pilot-v2"
OUT = BASE / "player-detector-pilot-evaluation-v1"


def trained_config():
    original = configuration()
    detector = replace(
        original.detector,
        checkpoint_path=str(TRAIN / "final-epoch-2.pth"),
        expected_class_names=["football_player"],
        class_map={0: "player"},
        class_thresholds={0: 0.35},
        tiled_class_ids=[0],
    )
    return replace(original, detector=detector)


def source_batches(spec, frames, detector, destination, *, reuse=None):
    reused = load_batches(reuse) if reuse else {}
    capture = cv2.VideoCapture(spec["video"])
    result = {}
    try:
        with destination.open("x") as stream:
            for number, frame in enumerate(frames):
                if frame in reused:
                    rows = reused[frame]
                else:
                    if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Missing/misaligned evaluation source")
                    rows = detector.detect(image, frame_index=frame, timestamp_seconds=frame / 25)
                result[frame] = rows
                stream.write(
                    json.dumps({"frame_index": frame, "detections": [d.to_dict() for d in rows]})
                    + "\n"
                )
                if number % 50 == 0:
                    print("Player detector frame", frame, number, "/", len(frames), flush=True)
    finally:
        capture.release()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "export", "static", "mot", "confirm"])
    args = parser.parse_args()
    if args.stage == "prepare":
        OUT.mkdir(exist_ok=False)
        original = json.loads((BASE / "native-player-detail-v1/locked-plan.json").read_text())
        write_json(
            OUT / "evaluation-plan.json",
            {
                "sources": original["sources"],
                "checkpoint": str(TRAIN / "final-epoch-2.pth"),
                "static_frames": "Each declared 250-frame excerpt every tenth frame",
                "static_guard": "Per clip TP>=99% baseline, FP<=105%; combined TP>=101%. "
                "No confidence sweep or checkpoint selection.",
                "dense_guard": "All IDF1/HOTA/IDSW/coverage99%/FP105% gates vs frozen ByteTrack, "
                "with aggregate TP>=101%; no automatic promotion even on a pass.",
                "confirmation": {"start": 4250, "stop": 4500, "source": "day-validation-118575"},
                "script_sha256": sha256_file(__import__("pathlib").Path(__file__)),
                "limits": "Two training games, one exposed validation game and new-time check only. "
                "No final 118577, no ball model, no test set inspection. Fixed epoch 2.",
            },
        )
        return
    plan = json.loads((OUT / "evaluation-plan.json").read_text())
    if args.stage == "export":
        if json.loads((TRAIN / "status.json").read_text())["status"] != "completed":
            raise ValueError("Training did not complete")
        result = convert_checkpoint(
            TRAIN / "training/checkpoint_1.ckpt",
            output_path=TRAIN / "final-epoch-2.pth",
            postcheck=True,
        )
        write_json(OUT / "export-receipt.json", result)
        return
    if (
        sha256_file(TRAIN / "final-epoch-2.pth")
        != json.loads((OUT / "export-receipt.json").read_text())["output_sha256"]
    ):
        raise ValueError("Fixed final checkpoint changed")
    if args.stage in {"mot", "confirm"}:
        previous = "static" if args.stage == "mot" else "mot"
        if not json.loads((OUT / previous / "comparison.json").read_text())["passed"]:
            raise ValueError("Prior screen failed; do not consume more inference or reserved time")
    target = OUT / args.stage
    target.mkdir(exist_ok=False)
    selected = trained_config()
    detector = RFDETRDetector(selected.detector)
    sources = plan["sources"]
    if args.stage == "confirm":
        original = sources[plan["confirmation"]["source"]]
        sources = {"day-confirm-4250": {**original, "start": 4250, "stop": 4500}}
    report = {"clips": {}}
    for clip, spec in sources.items():
        folder = target / clip
        folder.mkdir()
        frames = list(range(spec["start"], spec["stop"], 10 if args.stage == "static" else 1))
        base_config = config_for(clip)
        width, height = (4096, 1080) if clip.startswith("day") else (3840, 1906)
        field = PitchRegionFilter(base_config.field_filter, width=width, height=height)
        reuse = OUT / "static" / clip / "trained-raw.jsonl" if args.stage == "mot" else None
        trained = source_batches(spec, frames, detector, folder / "trained-raw.jsonl", reuse=reuse)
        if args.stage == "confirm":
            generic = RFDETRDetector(base_config.detector)
            baseline = source_batches(spec, frames, generic, folder / "baseline-raw.jsonl")
        else:
            baseline = load_batches(__import__("pathlib").Path(spec["raw"]))
        truth = truth_for(spec["labels"], frames)
        result = {}
        for name, raw in [("baseline", baseline), ("trained", trained)]:
            batches = {
                f: prepare_observations(raw[f], base_config, field_filter=field) for f in frames
            }
            if args.stage == "static":
                metrics = {"TP": 0, "FP": 0, "FN": 0}
                for frame in frames:
                    matched = len(match([b for _, b in truth[frame]], batches[frame]))
                    metrics["TP"] += matched
                    metrics["FP"] += len(batches[frame]) - matched
                    metrics["FN"] += len(truth[frame]) - matched
            else:
                rows, timing = run_arm(batches, {}, base_config, "bytetrack")
                (folder / f"{name}-tracked.jsonl").write_text(
                    "".join(json.dumps(d.to_dict()) + "\n" for d in rows)
                )
                metrics = evaluate_identities(
                    rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
                )
                metrics["timing"] = timing
            result[name] = metrics
        report["clips"][clip] = result
        print(clip, result, flush=True)
    values = list(report["clips"].values())
    if args.stage == "static":
        guards = [
            {
                "coverage99%": v["trained"]["TP"] >= 0.99 * v["baseline"]["TP"],
                "unmatched105%": v["trained"]["FP"] <= 1.05 * v["baseline"]["FP"],
            }
            for v in values
        ]
        gain = sum(v["trained"]["TP"] for v in values) >= 1.01 * sum(
            v["baseline"]["TP"] for v in values
        )
    else:
        guards = [gates(v["baseline"], v["trained"]) for v in values]
        gain = sum(v["trained"]["CLR_TP"] for v in values) >= 1.01 * sum(
            v["baseline"]["CLR_TP"] for v in values
        )
    report.update(
        guards=guards,
        meaningful_gain=gain,
        passed=gain and all(all(g.values()) for g in guards),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("PASS:", report["passed"], flush=True)


if __name__ == "__main__":
    main()
