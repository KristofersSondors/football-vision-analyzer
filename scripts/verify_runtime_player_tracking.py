"""Reproduce measured-only runtime memory and fixed-camera pitch experiments."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from benchmark_day_player_pitch import configuration
from benchmark_player_motion_candidates import load_batches
from benchmark_player_runtime_memory import ARMS, ROOT, prepare_observations, run_arm

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

BASE = ROOT / "outputs/player-tracking"
METRICS = [
    "IDF1",
    "IDTP",
    "IDFP",
    "IDFN",
    "HOTA",
    "AssA",
    "DetA",
    "IDSW",
    "Frag",
    "CLR_TP",
    "CLR_FN",
    "CLR_FP",
    "tracked_observations",
    "evaluated_frames",
]


def check_result(rows, path, metrics, truth, frames):
    if [d.to_dict() for d in rows] != [json.loads(line) for line in path.read_text().splitlines()]:
        raise ValueError(f"Source predictions not reproduced: {path}")
    value = evaluate_identities(
        rows, truth, frames, trackeval_root=ROOT / "outputs/dependencies/TrackEval"
    )
    if any(not np.isclose(value[k], metrics[k], atol=1e-12, rtol=0) for k in METRICS):
        raise ValueError(f"Metrics not reproduced: {path}")


def ground_truth(path, frames):
    gt = np.loadtxt(path, delimiter=",")
    return {
        f: [(int(i), [x, y, x + w, y + h]) for _, i, x, y, w, h, *_ in gt[gt[:, 0] == f]]
        for f in frames
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    folder = BASE / "runtime-memory-v1"
    plan = json.loads((folder / "locked-plan.json").read_text())
    report = json.loads((folder / "comparison.json").read_text())
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    # JSON converts integer class-map keys to strings; compare like serializations.
    serialized_config = json.loads(json.dumps(config.to_dict()))
    if serialized_config != plan["pipeline"] or report["selected_for_fresh_check"] is not None:
        raise ValueError("Unexpected promotion or default configuration change")
    for name, checksum in plan["source_sha256"].items():
        path = (
            ROOT
            / ("scripts" if name.startswith("benchmark_") else "src/football_vision/tracking")
            / name
        )
        if sha256_file(path) != checksum:
            raise ValueError(f"Locked runtime source changed: {name}")
    receipts = []
    for clip, spec in plan["sources"].items():
        inputs = folder / clip / "inputs"
        manifest = json.loads((inputs / "manifest.json").read_text())
        if sha256_file(Path(spec["labels"])) != manifest["labels_sha256"]:
            raise ValueError("Player identity annotation checksum changed")
        if sha256_file(Path(spec["video"])) != manifest["video_sha256"]:
            raise ValueError("Source video checksum changed")
        if sha256_file(inputs / "detections.jsonl") != manifest["input_observation_sha256"]:
            raise ValueError("Source observation cache changed")
        if sha256_file(inputs / "embeddings.npz") != manifest["embedding_sha256"]:
            raise ValueError("Source embedding cache changed")
        if spec["raw"] and sha256_file(Path(spec["raw"])) != plan["raw_sha256"][clip]:
            raise ValueError("Original raw proposal cache changed")
        batches = load_batches(inputs / "detections.jsonl")
        # Loader deliberately preserves tags and source order; no features are recomputed.
        features = {
            int(k): v for k, v in np.load(inputs / "embeddings.npz", allow_pickle=False).items()
        }
        frames = list(range(spec["start"], spec["stop"]))
        if sorted(batches) != frames or sorted(features) != frames:
            raise ValueError("Frame coverage changed")
        if any(
            features[f].shape != (len(batches[f]), 512)
            or not np.isfinite(features[f]).all()
            or (np.linalg.norm(features[f], axis=1) < 1e-12).any()
            for f in frames
        ):
            raise ValueError("Embeddings must align with actual source observations")
        truth = ground_truth(spec["labels"], frames)
        for arm in ARMS:
            rows, runtime = run_arm(batches, features, config, arm)
            metrics = report["clips"][clip][arm]
            check_result(rows, folder / clip / arm / "detections.jsonl", metrics, truth, frames)
            for key in ["clean_bank_observations", "memory_cost_rows", "memory_allowed_pairs"]:
                if runtime[key] != metrics["runtime"][key]:
                    raise ValueError("Causal memory admission/use was not reproduced")
            receipts.append({"clip": clip, "arm": arm, "identical_predictions": True})
        print(f"Verified six runtime arms: {clip}", flush=True)
    day = BASE / "day-pitch-calibration-v1"
    day_plan = json.loads((day / "locked-plan.json").read_text())
    day_config = configuration()
    if sha256_file(ROOT / "scripts/benchmark_day_player_pitch.py") != day_plan["script_sha256"]:
        raise ValueError("Day boundary source changed after locking")
    for stage in ["screen", "confirm"]:
        record = json.loads((day / stage / "comparison.json").read_text())
        raw = (
            folder / "day-validation-118575/inputs/raw-detections.jsonl"
            if stage == "screen"
            else day / stage / "raw-detections.jsonl"
        )
        if sha256_file(raw) != record["raw_sha256"]:
            raise ValueError("Day proposal source changed")
        frames = record["frames"]
        raw_batches = load_batches(raw)
        truth = ground_truth(day_plan["labels"], frames)
        field = PitchRegionFilter(day_config.field_filter, width=4096, height=1080)
        for gate_name, gate in [("ungated", None), ("pitch", field)]:
            batches = {
                f: prepare_observations(raw_batches[f], day_config, field_filter=gate)
                for f in frames
            }
            for arm in day_plan["arms"]:
                name = f"{gate_name}-{arm}"
                rows, _ = run_arm(batches, {}, day_config, arm)
                # The field classifier may change tags, but never position, confidence or time.
                for d in rows:
                    source = next(
                        x for x in raw_batches[d.frame_index] if x.detection_id == d.detection_id
                    )
                    changed = replace(
                        d,
                        track_id=source.track_id,
                        participant_status=source.participant_status,
                        field_filter_accepted=source.field_filter_accepted,
                    )
                    if changed != source:
                        raise ValueError("Day result altered more than identity/pitch flags")
                check_result(
                    rows, day / stage / f"{name}.jsonl", record["arms"][name], truth, frames
                )
                receipts.append(
                    {"clip": f"day-{stage}", "arm": name, "identical_predictions": True}
                )
        print(f"Verified four fixed-camera pitch arms: {stage}", flush=True)
    sources = [
        ROOT / "scripts" / name
        for name in [
            "benchmark_player_runtime_memory.py",
            "benchmark_day_player_pitch.py",
            "inspect_day_player_pitch.py",
            "verify_runtime_player_tracking.py",
            "render_day_pitch_comparison.py",
            "smoke_day_player_preset.py",
        ]
    ]
    sources += [
        ROOT / "src/football_vision/tracking" / name
        for name in [
            "appearance_memory.py",
            "boxmot_memory.py",
            "boxmot_reid.py",
            "motion_candidates.py",
            "bytetrack.py",
        ]
    ]
    sources += [
        ROOT / "src/football_vision/evaluation/player_identity.py",
        ROOT / "src/football_vision/calibration/field_region.py",
        ROOT / "configs/player-high-detail-night.json",
        ROOT / "configs/player-high-detail-day-118575.json",
        ROOT / "tests/unit/test_runtime_appearance_memory.py",
        ROOT / "tests/unit/test_day_player_pitch_preset.py",
        ROOT / "tests/integration/test_runtime_memory_adapter.py",
    ]
    preset = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    if preset.field_filter != day_config.field_filter or preset.tracking != config.tracking:
        raise ValueError("Published camera preset differs from tested boundary/tracker")
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        destination = out / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[relative.as_posix()] = sha256_file(path)
    aggregate = {
        arm: {
            "macro_mean_IDF1": float(np.mean([c[arm]["IDF1"] for c in report["clips"].values()])),
            "sum_IDSW": sum(c[arm]["IDSW"] for c in report["clips"].values()),
        }
        for arm in ARMS
    }
    (out / "verification.json").write_text(
        json.dumps(
            {
                "reproduced_results": receipts,
                "result_count": len(receipts),
                "runtime_aggregate_six_clips": aggregate,
                "source_sha256": hashes,
                "normal_config_unchanged": True,
                "final_reserve_opened": False,
                "limits": "Exact cached-proposal replay, not independent neural inference. "
                "Validation game and training-match excerpts, not final results; macro average is not global IDF1.",
            },
            indent=2,
        )
    )
    print(f"Reproduced {len(receipts)} tracking results exactly", flush=True)


if __name__ == "__main__":
    main()
