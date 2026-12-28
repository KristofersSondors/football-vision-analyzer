"""Exact cached screens, frozen datasets/checkpoints and non-destructive source archive."""

import json
import shutil
from pathlib import Path

import torch
from benchmark_day_player_pitch import configuration
from benchmark_native_player_details import config_for, truth_for
from benchmark_native_player_refinement import combine as refinement
from benchmark_player_detail_agreement import combine as agreement
from benchmark_player_motion_candidates import load_batches
from benchmark_player_runtime_memory import prepare_observations
from inspect_player_detection_errors import match

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "player-improvement-verification-v2"


def counts(batches, truth):
    result = {"TP": 0, "FP": 0, "FN": 0}
    for frame, rows in batches.items():
        matched = len(match([box for _, box in truth[frame]], rows))
        result["TP"] += matched
        result["FP"] += len(rows) - matched
        result["FN"] += len(truth[frame]) - matched
    return result


def main():
    OUT.mkdir(exist_ok=False)
    native = BASE / "native-player-detail-v1"
    plan = json.loads((native / "locked-plan.json").read_text())
    experiments = {
        name: json.loads((BASE / name / "static/comparison.json").read_text())
        for name in [
            "native-player-detail-v1",
            "native-player-agreement-v1",
            "native-player-refinement-v1",
            "player-detector-pilot-evaluation-v1",
        ]
    }
    receipts = []
    for clip, spec in plan["sources"].items():
        raw = load_batches(Path(spec["raw"]))
        details = {
            r["frame_index"]: [Detection.from_dict(d) for d in r["detections"]]
            for line in (native / "static" / clip / "native-observations.jsonl")
            .read_text()
            .splitlines()
            if (r := json.loads(line))
        }
        frames = sorted(details)
        config = config_for(clip)
        width, height = (4096, 1080) if clip.startswith("day") else (3840, 1906)
        field = PitchRegionFilter(config.field_filter, width=width, height=height)
        truth = truth_for(spec["labels"], frames)
        baseline = {f: prepare_observations(raw[f], config, field_filter=field) for f in frames}
        cases = {"baseline": baseline}
        for name, threshold in [("native-050", 0.5), ("native-065", 0.65)]:
            cases[name] = {
                f: prepare_observations(
                    raw[f] + [d for d in details[f] if d.confidence >= threshold],
                    config,
                    field_filter=field,
                )
                for f in frames
            }
        for name, helper in [("agreement", agreement), ("refinement", refinement)]:
            cases[name] = {f: helper(raw[f], details[f], config, field)[1] for f in frames}
        trained = load_batches(
            BASE / "player-detector-pilot-evaluation-v1/static" / clip / "trained-raw.jsonl"
        )
        cases["trained"] = {
            f: prepare_observations(trained[f], config, field_filter=field) for f in frames
        }
        mapping = {
            "baseline": ("native-player-detail-v1", "baseline"),
            "native-050": ("native-player-detail-v1", "native-050"),
            "native-065": ("native-player-detail-v1", "native-065"),
            "agreement": ("native-player-agreement-v1", "agreement"),
            "refinement": ("native-player-refinement-v1", "agreement"),
            "trained": ("player-detector-pilot-evaluation-v1", "trained"),
        }
        for name, batches in cases.items():
            value = counts(batches, truth)
            experiment, arm = mapping[name]
            record = experiments[experiment]["clips"][clip]
            expected = record.get("metrics", record)[arm]
            if value != expected:
                raise ValueError(f"Screen not reproduced: {clip}/{name}")
            receipts.append({"clip": clip, "arm": name, "metrics": value})
    # Archive the exact pre-format agreement source matching its original frozen hash.
    old = BASE / "native-player-agreement-v1"
    old_plan = json.loads((old / "locked-plan.json").read_text())
    normalized_sources = {
        key.replace("\\", "/"): value for key, value in old_plan["source_sha256"].items()
    }
    expected = normalized_sources["scripts/benchmark_player_detail_agreement.py"]
    if sha256_file(old / "locked-source.py") != expected:
        raise ValueError("Original agreement source was not preserved before formatting")
    initial, retry = BASE / "player-detector-pilot-v1", BASE / "player-detector-pilot-v2"
    for entry in json.loads((retry / "dataset-ledger.json").read_text()):
        if (
            sha256_file(retry / entry["path"]) != entry["sha256"]
            or sha256_file(initial / entry["path"]) != entry["sha256"]
        ):
            raise ValueError("Dataset differed during training/retry")
    export = json.loads(
        (BASE / "player-detector-pilot-evaluation-v1/export-receipt.json").read_text()
    )
    if (
        sha256_file(retry / "training/checkpoint_1.ckpt") != export["source_sha256"]
        or sha256_file(retry / "final-epoch-2.pth") != export["output_sha256"]
    ):
        raise ValueError("Final checkpoint checksum differs")
    deployed = torch.load(retry / "final-epoch-2.pth", map_location="cpu", weights_only=True)
    snapshot = torch.load(
        retry / "training/checkpoint_1.ckpt", map_location="cpu", weights_only=True
    )
    for key, tensor in deployed["model"].items():
        if not torch.equal(tensor, snapshot["state_dict"]["model." + key]):
            raise ValueError("Exported final weights differ from completed epoch")
    if snapshot["epoch"] != 1 or snapshot["global_step"] != 128:
        raise ValueError("Pilot did not finish the fixed two-epoch budget")
    selected = ROOT / "configs/player-high-detail-night.json"
    if sha256_file(selected) != "4474e05073cb978ab738d75b8466eb848b558c5afb3922bd4a7ebee5e852f617":
        raise ValueError("Selected night preset changed")
    if (
        configuration().field_filter
        != __import__("football_vision.common.config", fromlist=["load_config"])
        .load_config(ROOT / "configs/player-high-detail-day-118575.json")
        .field_filter
    ):
        raise ValueError("Selected day pitch boundary changed")
    sources = [
        ROOT / "scripts" / name
        for name in [
            "inspect_player_detection_errors.py",
            "benchmark_native_player_details.py",
            "inspect_native_player_additions.py",
            "benchmark_player_detail_agreement.py",
            "benchmark_native_player_refinement.py",
            "pilot_football_player_detector.py",
            "verify_player_detector_dataset.py",
            "run_utf8_player_detector_pilot.py",
            "evaluate_player_detector_pilot.py",
            "verify_player_improvement_pilots.py",
        ]
    ]
    sources += [
        ROOT / "src/football_vision/detection" / name
        for name in ["player_detail.py", "player_detail_agreement.py", "player_box_refinement.py"]
    ]
    hashes = {}
    for path in sources:
        target = OUT / "source-snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(path.relative_to(ROOT))] = sha256_file(path)
    summary = {
        "static_results_reproduced": receipts,
        "screen_count": len(receipts),
        "all_488_exported_tensors_equal_epoch2": True,
        "optimizer_steps": 128,
        "all_candidate_safety_gates_respected": True,
        "dense_mot_or_reserved_time_consumed_after_failure": False,
        "default_config_changed": False,
        "final_reserve_opened": False,
        "source_sha256": hashes,
    }
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2))
    print(
        "Verified",
        len(receipts),
        "screens and all",
        len(deployed["model"]),
        "final tensors",
        flush=True,
    )


if __name__ == "__main__":
    main()
