"""Controlled recovery around the trained high-precision detector, never fake positions."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import torch
from benchmark_native_player_details import truth_for
from benchmark_player_runtime_memory import prepare_observations, run_arm
from evaluate_expanded_players import configuration, raw_batches
from expanded_player_detector import OUT as PARENT
from expanded_player_detector import ROOT, write
from expanded_player_detector import plan as parent_plan

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.tracklet_linking import TrackletLinkConfig

OUT = PARENT.parent / "precision-recall-continuity-v1"


def profiles():
    return {
        "high-default": {},
        "high-center": {"state_representation": "xcycwh"},
        "high-long-center": {"state_representation": "xcycwh", "lost_track_buffer": 75},
        "high-long-tight": {
            "state_representation": "xcycwh",
            "lost_track_buffer": 75,
            "minimum_iou_threshold": 0.2,
        },
        "weak-standard": {"weak": True},
        "weak-guarded": {
            "weak": True,
            "minimum_low_confidence_iou": 0.4,
            "low_confidence_max_gap_seconds": 0.3,
            "low_confidence_strong_anchor_seconds": 0.75,
        },
        "weak-long-center": {
            "weak": True,
            "state_representation": "xcycwh",
            "lost_track_buffer": 75,
            "minimum_low_confidence_iou": 0.4,
            "low_confidence_max_gap_seconds": 0.3,
            "low_confidence_strong_anchor_seconds": 0.75,
        },
        "weak-long-tight": {
            "weak": True,
            "state_representation": "xcycwh",
            "lost_track_buffer": 75,
            "minimum_iou_threshold": 0.2,
            "minimum_low_confidence_iou": 0.4,
            "low_confidence_max_gap_seconds": 0.3,
            "low_confidence_strong_anchor_seconds": 0.75,
        },
    }


def prepare():
    parent = parent_plan()
    candidate = json.loads((PARENT / "candidate.json").read_text())
    completed = json.loads((PARENT / "campaign-status.json").read_text())
    if (
        completed["status"] != "completed"
        or sha256_file(Path(candidate["checkpoint"])) != candidate["sha256"]
    ):
        raise ValueError("Preserve the completed trained detector and its controls first")
    OUT.mkdir(exist_ok=False)
    hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/tracking/bytetrack.py",
        ROOT / "src/football_vision/tracking/tracklet_linking.py",
    ]:
        relative = path.relative_to(ROOT)
        dest = OUT / "source-snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[relative.as_posix()] = sha256_file(path)
    inputs = {}
    controls = json.loads((PARENT / "long-evaluation/comparison.json").read_text())
    for match in ["118575", "132831"]:
        inputs[match] = {
            "raw_sha256": sha256_file(PARENT / "long-evaluation" / match / "trained/raw.jsonl"),
            "controls": controls["sequences"][match],
        }
    write(
        OUT / "locked-plan.json",
        {
            "sources": parent["sources"],
            "candidate": candidate,
            "inputs": inputs,
            "profiles": profiles(),
            "source_sha256": hashes,
            "weak_floor": 0.1,
            "chunk_frames": 100,
            "frames": 3000,
            "control_result_sha256": sha256_file(PARENT / "long-evaluation/comparison.json"),
            "offline_profiles": {
                str(gap): asdict(
                    TrackletLinkConfig(
                        maximum_gap_seconds=gap, maximum_prediction_error_heights=1.0
                    )
                )
                for gap in [1.0, 2.0]
            },
            "hypothesis": "Retain exact cached high>=.35 measurements. Add only actual .10<=confidence<.35 observations from the same checkpoint and camera frames, tagged with unique weak source IDs. No confidence boosts. Birth/high threshold remains.35. Compare a fixed small set of state/lifetime and weak-continuation controls. Guarded weak observations require recent confirmed geometry and a recent strong anchor. No labels or future frames enter online tracking. Offline1s/2s joins change only noncoexisting identity aliases and never add coordinates.",
            "selection": "Both clips: IDSW<=80% of min(original,trained); CLR_TP>=99% of max(original,trained); matched precision TP/(TP+FP)>=trained precision minus .01 absolute; IDF1/HOTA nondecreasing vs trained. Highest macroIDF1 passing, ties fewer summed switches, then online over offline, then fewer tracking changes. All metrics reported even on failure. No automatic default replacement.",
            "confirmation_if_passes": {"source": "132831", "start": 3000, "stop": 4500},
            "limits": "Both two-minute clips are now exposed development data, not independent tests. Final118577 and previously reserved windows remain sealed. Confirm only a qualifying fixed candidate on new time. No training rerun, ball-model edits, guessed boxes, roster/player-count cap, or claim that every publisher box is visible. Unmatched includes real officials/staff not in player-only labels. Optional offline aliases are not live tracking.",
        },
    )


def plan():
    parent_plan()
    record = json.loads((OUT / "locked-plan.json").read_text())
    for relative, checksum in record["source_sha256"].items():
        if sha256_file(ROOT / relative) != checksum:
            raise ValueError("Continuity implementation changed after lock")
    if sha256_file(Path(record["candidate"]["checkpoint"])) != record["candidate"]["sha256"]:
        raise ValueError("High-precision model changed")
    return record


def source_batches(match, record, *, weak=False):
    high, config = raw_batches(match, "trained", parent_plan())
    if (
        sha256_file(PARENT / "long-evaluation" / match / "trained/raw.jsonl")
        != record["inputs"][match]["raw_sha256"]
    ):
        raise ValueError("Cached strong observations changed")
    if weak:
        folder = OUT / "weak-inputs" / match
        manifest = json.loads((folder / "manifest.json").read_text())
        for item in manifest["chunks"]:
            path = folder / item["file"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError("Actual weak observation cache changed")
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    value = json.loads(line)
                    frame = value["frame_index"]
                    for row in value["detections"]:
                        detection = Detection.from_dict(row)
                        if (
                            detection.frame_index != frame
                            or not record["weak_floor"] <= detection.confidence < 0.35
                            or not detection.detection_id.startswith("weak-")
                        ):
                            raise ValueError(
                                "Weak observation cannot masquerade as a strong measurement"
                            )
                        high[frame].append(detection)
    capture = cv2.VideoCapture(record["sources"][match]["video"])
    try:
        field = (
            PitchRegionFilter(
                config.field_filter, width=int(capture.get(3)), height=int(capture.get(4))
            )
            if config.field_filter.enabled
            else None
        )
    finally:
        capture.release()
    return {
        f: prepare_observations(rows, config, field_filter=field) for f, rows in high.items()
    }, config


def acquire(record):
    torch.set_num_threads(4)
    for match in record["inputs"]:
        folder = OUT / "weak-inputs" / match
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "manifest.json").exists():
            continue
        config = configuration(match, candidate=record["candidate"])
        detector_config = replace(
            config.detector,
            threshold=record["weak_floor"],
            class_thresholds={0: record["weak_floor"]},
        )
        detector = RFDETRDetector(detector_config)
        capture = cv2.VideoCapture(record["sources"][match]["video"])
        chunks = []
        try:
            for start in range(0, record["frames"], record["chunk_frames"]):
                name = f"frames-{start:05d}.jsonl"
                path, receipt = folder / name, folder / f"frames-{start:05d}.json"
                if receipt.exists():
                    value = json.loads(receipt.read_text())
                    if sha256_file(path) != value["sha256"]:
                        raise ValueError("Completed weak-input chunk changed")
                    chunks.append(value)
                    continue
                if path.exists():
                    raise ValueError("Partial weak-input chunk retained; inspect before resuming")
                capture.set(cv2.CAP_PROP_POS_FRAMES, start)
                count = 0
                with path.open("x", encoding="utf-8") as stream:
                    for frame in range(
                        start, min(start + record["chunk_frames"], record["frames"])
                    ):
                        ok, image = capture.read()
                        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                            raise ValueError("Weak detector source frame is misaligned")
                        raw = detector.detect(
                            image, frame_index=frame, timestamp_seconds=frame / 25
                        )
                        weak = [
                            replace(d, detection_id="weak-" + d.detection_id)
                            for d in raw
                            if record["weak_floor"] <= d.confidence < 0.35
                        ]
                        stream.write(
                            json.dumps(
                                {"frame_index": frame, "detections": [d.to_dict() for d in weak]}
                            )
                            + "\n"
                        )
                        count += len(weak)
                value = {
                    "file": name,
                    "sha256": sha256_file(path),
                    "start": start,
                    "stop": min(start + record["chunk_frames"], record["frames"]),
                    "weak_observations": count,
                }
                write(receipt, value)
                chunks.append(value)
                write(
                    OUT / "status.json",
                    {
                        "status": "acquiring_actual_weak_boxes",
                        "source": match,
                        "completed_frames": value["stop"],
                        "frames": record["frames"],
                        "default_changed": False,
                    },
                    exclusive=False,
                )
                print("WEAK OBSERVATIONS", match, value["stop"], "/", record["frames"], flush=True)
        finally:
            capture.release()
        write(
            folder / "manifest.json",
            {
                "chunks": chunks,
                "checkpoint_sha256": record["candidate"]["sha256"],
                "weak_floor": record["weak_floor"],
                "strong_observations_unchanged": True,
            },
        )
        del detector


def guards(metrics, controls):
    original, high = controls["baseline"], controls["trained"]
    return {
        "switches_20pct_better_both_controls": metrics["IDSW"]
        <= 0.8 * min(original["IDSW"], high["IDSW"]),
        "matched_coverage_99pct_best_control": metrics["CLR_TP"]
        >= 0.99 * max(original["CLR_TP"], high["CLR_TP"]),
        "precision_kept_within_1pp": metrics["CLR_TP"]
        / max(1, metrics["CLR_TP"] + metrics["CLR_FP"])
        >= high["CLR_TP"] / max(1, high["CLR_TP"] + high["CLR_FP"]) - 0.01,
        "IDF1_not_worse_than_trained": metrics["IDF1"] >= high["IDF1"] - 1e-12,
        "HOTA_not_worse_than_trained": metrics["HOTA"] >= high["HOTA"] - 1e-12,
    }


def screen(record, *, weak):
    target = OUT / ("weak-screen" if weak else "high-screen")
    target.mkdir(exist_ok=False)
    report = {}
    for match in record["inputs"]:
        batches, config = source_batches(match, record, weak=weak)
        truth = truth_for(record["sources"][match]["labels"], list(batches))
        folder = target / match
        folder.mkdir()
        report[match] = {}
        for name, spec in record["profiles"].items():
            if bool(spec.get("weak", False)) != weak:
                continue
            tracking = replace(config.tracking, **{k: v for k, v in spec.items() if k != "weak"})
            selected = replace(config, tracking=tracking)
            rows, timing = run_arm(batches, {}, selected, "bytetrack")
            path = folder / f"{name}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row.to_dict()) + "\n")
            metrics = evaluate_identities(
                rows, truth, list(batches), trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            if name == "high-default":
                expected = record["inputs"][match]["controls"]["trained"]
                if any(
                    metrics[k] != expected[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]
                ):
                    raise ValueError("Exact high-precision tracking control did not reproduce")
            prefixes = []
            for stop in [250, 500]:
                replay, _ = run_arm(
                    {f: r for f, r in batches.items() if f < stop}, {}, selected, "bytetrack"
                )
                if replay != [r for r in rows if r.frame_index < stop]:
                    raise ValueError("Online tracking depends on future frames")
                prefixes.append(stop)
            report[match][name] = {
                "metrics": metrics,
                "guards": guards(metrics, record["inputs"][match]["controls"]),
                "timing": timing,
                "prefixes_verified": prefixes,
                "tracked_sha256": sha256_file(path),
            }
            print(
                "CONTINUITY METRICS",
                match,
                name,
                {k: metrics[k] for k in ["IDF1", "HOTA", "IDSW", "CLR_TP", "CLR_FP"]},
                flush=True,
            )
    write(
        target / "comparison.json",
        {"sequences": report, "default_changed": False, "final_reserve_opened": False},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "high", "weak"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "acquire":
        acquire(plan())
    else:
        screen(plan(), weak=stage == "weak")
