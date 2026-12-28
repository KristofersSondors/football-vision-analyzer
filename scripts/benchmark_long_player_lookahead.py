"""Compare 0/1/2/3/5/10-second horizons on continuous thirty-second source blocks."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
from benchmark_native_player_details import truth_for
from benchmark_player_motion_candidates import gates, load_batches
from benchmark_player_runtime_memory import prepare_observations, run_arm

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.tracking.lookahead import LookaheadConfig
from football_vision.tracking.lookahead_fragments import resolve_fragment_lookahead

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "long-player-lookahead-v1"
HORIZONS = [0, 1, 2, 3, 5, 10]


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def sources():
    original = json.loads((BASE / "lookahead-player-fragments-v1/locked-plan.json").read_text())[
        "sources"
    ]
    return {
        "night-0-749": {
            **original["first"],
            "start": 0,
            "stop": 750,
            "reuse_raw": str(BASE / "runtime-memory-v1/first/inputs/raw-detections.jsonl"),
            "config": "configs/player-high-detail-night.json",
            "reference_predictions": original["first"]["predictions"],
        },
        "day-3250-3999": {
            **original["day-existing-confirm-3250"],
            "start": 3250,
            "stop": 4000,
            "reuse_raw": str(BASE / "day-pitch-calibration-v1/confirm/raw-detections.jsonl"),
            "config": "configs/player-high-detail-day-118575.json",
            "reference_predictions": original["day-existing-confirm-3250"]["predictions"],
        },
    }


def prepare():
    OUT.mkdir(exist_ok=False)
    specs = sources()
    for spec in specs.values():
        spec["video_sha256"] = sha256_file(Path(spec["video"]))
        spec["labels_sha256"] = sha256_file(Path(spec["labels"]))
        spec["reuse_raw_sha256"] = sha256_file(Path(spec["reuse_raw"]))
        spec["reference_predictions_sha256"] = sha256_file(Path(spec["reference_predictions"]))
        spec["config_sha256"] = sha256_file(ROOT / spec["config"])
    files = [
        Path(__file__),
        ROOT / "src/football_vision/tracking/lookahead.py",
        ROOT / "src/football_vision/tracking/lookahead_fragments.py",
        ROOT / "src/football_vision/tracking/bytetrack.py",
        ROOT / "src/football_vision/detection/rfdetr.py",
    ]
    hashes = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256_file(path)
    write_json(
        OUT / "locked-plan.json",
        {
            "sources": specs,
            "frame_rate": 25,
            "arms": {
                str(s): asdict(LookaheadConfig(seconds=s, maximum_missing_seconds=0.8))
                for s in HORIZONS
            },
            "source_sha256": hashes,
            "detector_weights": str(Path("data/local/models/rf-detr-small.pth")),
            "detector_weights_sha256": sha256_file(
                Path("data/local/models/rf-detr-small.pth")
            ),
            "selection": "Every source: IDF1/HOTA nondecreasing, IDSW no increase, matched >=99%, "
            "unmatched<=105% vs zero-lag. Require actual corrections and either total IDSW <=90% "
            "or macro mean IDF1 gain >=.01. Highest macro IDF1 passing, then lower delay. "
            "A gain over zero lag alone does not establish that more seconds beat the 1s control.",
            "hypothesis": "Only lookahead seconds vary. Same detector, exact same observations, "
            "pitch filter, ByteTrack admission, eight-path beam, .8s missing allowance and acceptance guards. "
            "The existing resolver batches encounters by horizon, so longer windows may also reduce "
            "decision opportunities; record those counts and abstentions instead of attributing all "
            "differences solely to better future evidence.",
            "context": "Existing excerpts are only 10s. Continuous 30s blocks allow meaningful 10s "
            "future evidence. First 250 raw frames reused exactly; next 500 inferred freshly per source. "
            "These are development extensions, not independent test games. Association finishes before GT scoring.",
            "fresh_if_passes": {"source": "day-3250-3999", "start": 4000, "stop": 4750},
            "limits": "No frozen final 118577, night reserved750-999 or day reserved2000-2249 touched. "
            "No training, ball changes, defaults, confidence relaxation or synthetic observations. "
            "Partial end windows abstain; do not interpret those as evaluated full 10s decisions. "
            "Full-frame fixed panoramas only; not a streaming endpoint or full-scene multi-person MHT.",
        },
    )


def locked_plan():
    plan = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Code differs from the frozen long-window protocol")
    for spec in plan["sources"].values():
        for key in ["video", "labels", "reuse_raw", "reference_predictions"]:
            if sha256_file(Path(spec[key])) != spec[key + "_sha256"]:
                raise ValueError("Original source or cache changed")
        if sha256_file(ROOT / spec["config"]) != spec["config_sha256"]:
            raise ValueError("Selected detector/tracker/pitch config changed")
    return plan


def acquire(plan):
    target = OUT / "inputs"
    target.mkdir(exist_ok=False)
    first_config = load_config(ROOT / next(iter(plan["sources"].values()))["config"])
    if sha256_file(Path(plan["detector_weights"])) != plan["detector_weights_sha256"]:
        raise ValueError("Generic detector weights changed")
    detector = RFDETRDetector(first_config.detector)
    progress = {}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        config = load_config(ROOT / spec["config"])
        if config.detector != first_config.detector:
            raise ValueError("Long-window controls require identical detector settings")
        cache = load_batches(Path(spec["reuse_raw"]))
        capture = cv2.VideoCapture(spec["video"])
        width, height = int(capture.get(3)), int(capture.get(4))
        if capture.get(5) != 25:
            raise ValueError("Expected actual source timing 25fps")
        field = PitchRegionFilter(config.field_filter, width=width, height=height)
        batches, new_count, cached_count = {}, 0, 0
        started = time.perf_counter()
        try:
            with (
                (folder / "raw-detections.jsonl").open("x") as raw_stream,
                (folder / "detections.jsonl").open("x") as stream,
            ):
                for frame in range(spec["start"], spec["stop"]):
                    if frame in cache:
                        raw = cache[frame]
                        cached_count += 1
                    else:
                        if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                        ok, image = capture.read()
                        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                            raise ValueError("Missing/misaligned continuous source frame")
                        raw = detector.detect(
                            image, frame_index=frame, timestamp_seconds=frame / 25
                        )
                        new_count += 1
                    batch = prepare_observations(raw, config, field_filter=field)
                    batches[frame] = batch
                    raw_stream.write(
                        json.dumps({"frame_index": frame, "detections": [d.to_dict() for d in raw]})
                        + "\n"
                    )
                    stream.write(
                        json.dumps(
                            {"frame_index": frame, "detections": [d.to_dict() for d in batch]}
                        )
                        + "\n"
                    )
                    if (frame - spec["start"]) % 100 == 0:
                        print(
                            name,
                            "continuous observations",
                            frame - spec["start"],
                            "/750",
                            flush=True,
                        )
        finally:
            capture.release()
        baseline, timing = run_arm(batches, {}, config, "bytetrack")
        reference = [
            json.loads(line)
            for line in Path(spec["reference_predictions"]).read_text().splitlines()
        ]
        prefix = [d.to_dict() for d in baseline if d.frame_index < spec["start"] + 250]
        if prefix != reference:
            raise ValueError(
                "Extending the sequence altered its existing 250-frame causal baseline"
            )
        (folder / "forward.jsonl").write_text(
            "".join(json.dumps(d.to_dict()) + "\n" for d in baseline)
        )
        receipt = {
            "cached_frames": cached_count,
            "fresh_frames": new_count,
            "preparation_seconds": time.perf_counter() - started,
            "causal_prefix_reproduced_exactly": True,
            "raw_sha256": sha256_file(folder / "raw-detections.jsonl"),
            "filtered_sha256": sha256_file(folder / "detections.jsonl"),
            "forward_sha256": sha256_file(folder / "forward.jsonl"),
            "association_timing": timing,
        }
        write_json(folder / "manifest.json", receipt)
        progress[name] = receipt
        # A progress snapshot may update; result/source files are never overwritten.
        (OUT / "acquisition-progress.json").write_text(json.dumps(progress, indent=2))
    write_json(OUT / "acquisition-complete.json", progress)


def evaluate(plan):
    if not (OUT / "acquisition-complete.json").exists():
        raise ValueError("Continuous observations are not fully staged")
    target = OUT / "screen"
    target.mkdir(exist_ok=False)
    report = {"clips": {}}
    for name, spec in plan["sources"].items():
        inputs = OUT / "inputs" / name
        receipt = json.loads((inputs / "manifest.json").read_text())
        if sha256_file(inputs / "forward.jsonl") != receipt["forward_sha256"]:
            raise ValueError("Forward observation cache changed")
        from football_vision.common.schemas import Detection

        rows = [
            Detection.from_dict(json.loads(line))
            for line in (inputs / "forward.jsonl").read_text().splitlines()
        ]
        frames = list(range(spec["start"], spec["stop"]))
        folder = target / name
        folder.mkdir()
        predictions, audits = {}, {}
        for arm, parameters in plan["arms"].items():
            started = time.perf_counter()
            result, audit = resolve_fragment_lookahead(
                rows, frames=frames, frame_rate=25, config=LookaheadConfig(**parameters)
            )
            audit["resolver_seconds"] = time.perf_counter() - started
            (folder / f"lookahead-{arm}.jsonl").write_text(
                "".join(json.dumps(d.to_dict()) + "\n" for d in result)
            )
            write_json(folder / f"audit-{arm}.json", audit)
            predictions[arm], audits[arm] = result, audit
            print(
                name, "resolved", arm, "seconds; changed", audit["changed_observations"], flush=True
            )
        truth = truth_for(spec["labels"], frames)
        metrics = {}
        for arm, result in predictions.items():
            value = evaluate_identities(
                result, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
            )
            audit = audits[arm]
            value.update(
                changed_observations=audit["changed_observations"],
                decision_events=len(audit["events"]),
                full_horizon_decisions=sum("decision_frame" in e for e in audit["events"]),
                accepted_encounters=sum(e["accepted"] for e in audit["events"]),
                abstention_reasons=dict(
                    Counter(e["reason"] for e in audit["events"] if not e["accepted"])
                ),
                max_future_seconds=audit["maximum_future_evidence_seconds"],
                resolver_seconds=audit["resolver_seconds"],
            )
            metrics[arm] = value
        for value in metrics.values():
            value["guards"] = gates(metrics["0"], value)
        report["clips"][name] = metrics
        print(
            name,
            {
                arm: {
                    k: value[k]
                    for k in [
                        "IDF1",
                        "HOTA",
                        "IDSW",
                        "accepted_encounters",
                        "full_horizon_decisions",
                    ]
                }
                for arm, value in metrics.items()
            },
            flush=True,
        )
    aggregate = {
        arm: {
            "macro_mean_IDF1": sum(c[arm]["IDF1"] for c in report["clips"].values())
            / len(report["clips"]),
            "sum_IDSW": sum(c[arm]["IDSW"] for c in report["clips"].values()),
            "sum_TP": sum(c[arm]["CLR_TP"] for c in report["clips"].values()),
            "sum_FP": sum(c[arm]["CLR_FP"] for c in report["clips"].values()),
        }
        for arm in plan["arms"]
    }
    passing = []
    for arm, value in aggregate.items():
        if arm == "0":
            continue
        safe = all(all(c[arm]["guards"].values()) for c in report["clips"].values())
        meaningful = (
            value["sum_IDSW"] <= 0.9 * aggregate["0"]["sum_IDSW"]
            or value["macro_mean_IDF1"] >= aggregate["0"]["macro_mean_IDF1"] + 0.01
        )
        active = any(c[arm]["changed_observations"] > 0 for c in report["clips"].values())
        if safe and meaningful and active:
            passing.append(arm)
    report.update(
        aggregate=aggregate,
        selected_for_confirmation=max(
            passing, key=lambda s: (aggregate[s]["macro_mean_IDF1"], -int(s)), default=None
        ),
        default_changed=False,
    )
    write_json(target / "comparison.json", report)
    print("AGGREGATE", aggregate, flush=True)
    print("SELECTED", report["selected_for_confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire", "screen"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        plan = locked_plan()
        acquire(plan) if args.stage == "acquire" else evaluate(plan)
