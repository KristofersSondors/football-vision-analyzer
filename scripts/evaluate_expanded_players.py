"""Two-minute same-input-policy detector/tracker comparisons with durable raw caches."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
from benchmark_native_player_details import truth_for
from benchmark_player_motion_candidates import gates
from benchmark_player_runtime_memory import prepare_observations, run_arm
from expanded_player_detector import OUT, ROOT, plan, write

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file
from football_vision.training.configuration_integrity import json_configuration_matches


def configuration(match, *, candidate=None):
    config = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    if match == "132831":
        # No GT-derived ROI or unverified camera-specific polygon is imported from another camera.
        config = replace(config, field_filter=replace(config.field_filter, enabled=False))
    if candidate:
        calibration = json.loads((OUT / "operating-point.json").read_text())
        if calibration["candidate_sha256"] != candidate["sha256"]:
            raise ValueError("Calibration belongs to a different detector")
        threshold = calibration["selected_threshold"]
        config = replace(
            config,
            detector=replace(
                config.detector,
                checkpoint_path=candidate["checkpoint"],
                expected_class_names=["football_player"],
                class_map={0: "player"},
                threshold=threshold,
                class_thresholds={0: threshold},
                tiled_class_ids=[0],
            ),
        )
    return config


def raw_batches(match, arm, record):
    folder = OUT / "long-evaluation" / match / arm
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "raw-manifest.json"
    raw_path = folder / "raw.jsonl"
    candidate = None
    if arm == "trained" or match == "132831":
        candidate = json.loads((OUT / "candidate.json").read_text())
        if sha256_file(Path(candidate["checkpoint"])) != candidate["sha256"]:
            raise ValueError("Candidate changed before prospective evaluation")
    config = configuration(match, candidate=candidate if arm == "trained" else None)
    if manifest.exists():
        receipt = json.loads(manifest.read_text())
        if sha256_file(raw_path) != receipt["sha256"] or not json_configuration_matches(
            config.to_dict(), receipt["pipeline"]
        ):
            raise ValueError("Raw inference cache no longer matches fixed policy")
    else:
        if raw_path.exists():
            raise ValueError("Incomplete raw cache retained; do not silently overwrite it")
        detector = RFDETRDetector(config.detector)
        spec = record["sources"][match]
        interval = next(v for v in record["long_evaluation"] if v["match"] == match)
        capture = cv2.VideoCapture(spec["video"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, interval["start"])
        started = time.perf_counter()
        try:
            with raw_path.open("x", encoding="utf-8") as stream:
                for frame in range(interval["start"], interval["stop"]):
                    ok, image = capture.read()
                    if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                        raise ValueError("Missing or misaligned long evaluation frame")
                    rows = detector.detect(image, frame_index=frame, timestamp_seconds=frame / 25)
                    stream.write(
                        json.dumps(
                            {"frame_index": frame, "detections": [v.to_dict() for v in rows]}
                        )
                        + "\n"
                    )
                    if frame % 100 == 0:
                        stream.flush()
                        print(
                            "LONG DETECTOR",
                            match,
                            arm,
                            frame - interval["start"],
                            "/",
                            interval["stop"] - interval["start"],
                            "seconds",
                            round(time.perf_counter() - started, 1),
                            flush=True,
                        )
        finally:
            capture.release()
        write(
            manifest,
            {
                "sha256": sha256_file(raw_path),
                "pipeline": config.to_dict(),
                "candidate_sha256": candidate["sha256"] if arm == "trained" else None,
                "source_video_sha256": spec["video_sha256"],
                "seconds": time.perf_counter() - started,
                "scope": "Two continuous minutes. Fresh camera has no imported/GT-derived field polygon; both arms identical. MOT player labels omit officials, so unmatched includes real officials/staff.",
            },
        )
    batches = {}
    with raw_path.open(encoding="utf-8") as stream:
        for line in stream:
            value = json.loads(line)
            frame = value["frame_index"]
            if frame in batches or frame != len(batches):
                raise ValueError("Non-contiguous or duplicate long source cache")
            batches[frame] = [Detection.from_dict(v) for v in value["detections"]]
    if len(batches) != 3000:
        raise ValueError("Long inference must include every frame, not just detected frames")
    return batches, config


def evaluate(match, arm, record):
    folder = OUT / "long-evaluation" / match / arm
    if (folder / "metrics.json").exists():
        raise ValueError("Evaluation already completed; use verification for replay")
    raw, config = raw_batches(match, arm, record)
    capture = cv2.VideoCapture(record["sources"][match]["video"])
    try:
        width, height = int(capture.get(3)), int(capture.get(4))
    finally:
        capture.release()
    field = (
        PitchRegionFilter(config.field_filter, width=width, height=height)
        if config.field_filter.enabled
        else None
    )
    batches = {
        frame: prepare_observations(rows, config, field_filter=field) for frame, rows in raw.items()
    }
    rows, timing = run_arm(batches, {}, config, "bytetrack")
    frames = list(batches)
    metrics = evaluate_identities(
        rows,
        truth_for(record["sources"][match]["labels"], frames),
        frames,
        trackeval_root=ROOT / "outputs/dependencies/TrackEval",
    )
    path = folder / "tracked.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for detection in rows:
            stream.write(json.dumps(detection.to_dict()) + "\n")
    write(
        folder / "metrics.json",
        {
            "metrics": metrics,
            "timing": timing,
            "tracked_sha256": sha256_file(path),
            "source_frames": len(batches),
            "pipeline": config.to_dict(),
            "final_reserve_opened": False,
        },
    )
    print("LONG METRICS", match, arm, json.dumps(metrics), flush=True)


def compare(record):
    results = {}
    for spec in record["long_evaluation"]:
        match = spec["match"]
        values = {
            arm: json.loads((OUT / "long-evaluation" / match / arm / "metrics.json").read_text())[
                "metrics"
            ]
            for arm in ["baseline", "trained"]
        }
        results[match] = {**values, "guards": gates(values["baseline"], values["trained"])}
    write(
        OUT / "long-evaluation" / "comparison.json",
        {
            "sequences": results,
            "target": "20% aggregate IDSW reduction plus all per-sequence coverage/FP/IDF1/HOTA guards",
            "default_changed": False,
            "final_reserve_opened": False,
            "limits": record["limits"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "trained", "compare"])
    parser.add_argument("--match", choices=["118575", "132831"])
    args = parser.parse_args()
    record = plan()
    if args.stage == "compare":
        compare(record)
    else:
        if args.match is None:
            parser.error("--match is required for inference")
        evaluate(args.match, args.stage, record)
