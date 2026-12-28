"""Separate operating-point study of the fixed final trained player detector.

Confidence cutoffs are chosen on day validation only, then tested unchanged on
night excerpts. This is not a reinterpretation of the earlier failed .35 trial.
"""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

from benchmark_native_player_details import ROOT, config_for, truth_for
from benchmark_player_motion_candidates import load_batches
from benchmark_player_runtime_memory import prepare_observations
from evaluate_player_detector_pilot import source_batches, trained_config
from inspect_player_detection_errors import match

from football_vision.calibration import PitchRegionFilter
from football_vision.detection.player_ensemble import merge_player_detectors
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.pipeline import sha256_file

BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "player-detector-operating-point-v1"


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    OUT.mkdir(exist_ok=False)
    original = json.loads((BASE / "native-player-detail-v1/locked-plan.json").read_text())
    receipt = json.loads(
        (BASE / "player-detector-pilot-evaluation-v1/export-receipt.json").read_text()
    )
    plan = {
        "sources": original["sources"],
        "weights": receipt["output_checkpoint"],
        "weights_sha256": receipt["output_sha256"],
        "acquisition_threshold": 0.05,
        "replacement_thresholds": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
        "ensemble_thresholds": [0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80],
        "calibration_source": "day-validation-118575",
        "sample_step": 10,
        "calibration_selection": "For each strategy separately, select maximum TP with TP>=99% "
        "and FP<=105% of causal detector on day validation only. Tie fewer FP then higher cutoff. "
        "One fixed operating point per strategy before reading night transfer scores.",
        "static_selection": "Each clip TP>=99%, FP<=105%; total TP>=101% baseline. Highest total "
        "TP passing then fewer FP; replacement before ensemble on tie. No night threshold retuning.",
        "dense_selection": "Selected strategy only. Each clip IDF1/HOTA nondecreasing, switches "
        "not increased, TP>=99%, FP<=105%; aggregate TP>=101%. Then both fresh time checks.",
        "tracker_admission": "Replacement uses its selected cutoff for high-confidence and new-track "
        "activation thresholds so a new detector score scale is not compared to arbitrary old .35. "
        "Other ByteTrack geometry/lifecycle unchanged. Ensemble additions always >=.35; normal "
        "tracker unchanged. No confidence values are transformed or boosted.",
        "fresh_if_passes": [
            {"source": "day-validation-118575", "start": 4250, "stop": 4500},
            {"source": "first", "start": 3000, "stop": 3250},
        ],
        "limits": "New post-failure calibration study, not the old fixed-threshold protocol. "
        "Day is already exposed validation, night is exposed training-match moments, not an "
        "independent test. Final118577 and old reserved windows untouched. No new training, "
        "ball/labels/splits/preset changes. Ensemble can cost a second detector pass and may "
        "still admit officials; player-only labels do not contain referees.",
        "source_sha256": {},
    }
    for spec in plan["sources"].values():
        for key in ["video", "labels", "raw"]:
            spec[key + "_sha256"] = sha256_file(Path(spec[key]))
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/detection/player_ensemble.py",
        ROOT / "scripts/evaluate_player_detector_pilot.py",
        ROOT / "src/football_vision/detection/rfdetr.py",
    ]:
        relative = path.relative_to(ROOT)
        dest = OUT / "source-snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        plan["source_sha256"][relative.as_posix()] = sha256_file(path)
    write_json(OUT / "locked-plan.json", plan)


def check_plan():
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if sha256_file(Path(plan["weights"])) != plan["weights_sha256"]:
        raise ValueError("Fixed final trained detector changed")
    for relative, expected in plan["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Operating-point code changed after lock")
    for spec in plan["sources"].values():
        for key in ["video", "labels", "raw"]:
            if sha256_file(Path(spec[key])) != spec[key + "_sha256"]:
                raise ValueError("Source footage/labels/baseline changed")
    return plan


def detector_for(plan):
    selected = trained_config()
    return RFDETRDetector(
        replace(
            selected.detector,
            threshold=plan["acquisition_threshold"],
            class_thresholds={0: plan["acquisition_threshold"]},
        )
    )


def context(name, spec, frames):
    config = config_for(name)
    width, height = (4096, 1080) if name.startswith("day") else (3840, 1906)
    field = PitchRegionFilter(config.field_filter, width=width, height=height)
    raw = load_batches(Path(spec["raw"]))
    baseline = {f: prepare_observations(raw[f], config, field_filter=field) for f in frames}
    return config, field, baseline


def candidate_batches(raw, baseline, config, field, threshold, strategy):
    result = {}
    for f in baseline:
        selected = [d for d in raw[f] if d.confidence >= threshold]
        selected = prepare_observations(selected, config, field_filter=field)
        result[f] = (
            selected
            if strategy == "replacement"
            else merge_player_detectors(baseline[f], selected, minimum_confidence=threshold)
        )
    return result


def score(batches, truth):
    result = {"TP": 0, "FP": 0, "FN": 0}
    for f, batch in batches.items():
        correct = len(match([box for _, box in truth[f]], batch))
        result["TP"] += correct
        result["FP"] += len(batch) - correct
        result["FN"] += len(truth[f]) - correct
    return result


def calibrate(plan):
    target = OUT / "calibration"
    target.mkdir(exist_ok=False)
    name = plan["calibration_source"]
    spec = plan["sources"][name]
    frames = list(range(spec["start"], spec["stop"], plan["sample_step"]))
    detector = detector_for(plan)
    raw = source_batches(spec, frames, detector, target / "trained-raw.jsonl")
    config, field, baseline = context(name, spec, frames)
    truth = truth_for(spec["labels"], frames)
    control, report, selected = score(baseline, truth), {}, {}
    for strategy, key in [
        ("replacement", "replacement_thresholds"),
        ("ensemble", "ensemble_thresholds"),
    ]:
        results = {}
        for cutoff in plan[key]:
            batches = candidate_batches(raw, baseline, config, field, cutoff, strategy)
            metrics = score(batches, truth)
            metrics["safe"] = (
                metrics["TP"] >= 0.99 * control["TP"] and metrics["FP"] <= 1.05 * control["FP"]
            )
            results[str(cutoff)] = metrics
        passing = [float(t) for t, value in results.items() if value["safe"]]
        chosen = max(
            passing, key=lambda t: (results[str(t)]["TP"], -results[str(t)]["FP"], t), default=None
        )
        selected[strategy], report[strategy] = chosen, results
    write_json(
        target / "comparison.json",
        {
            "baseline": control,
            "curves": report,
            "selected": selected,
            "source": name,
            "night_transfer_scored": False,
        },
    )
    print("CALIBRATION", control, selected, report, flush=True)


def static(plan):
    calibration = json.loads((OUT / "calibration/comparison.json").read_text())
    selected = {s: t for s, t in calibration["selected"].items() if t is not None}
    if not selected:
        print("No safe validation operating point; do not consume transfer/fresh footage.")
        return
    target = OUT / "static"
    target.mkdir(exist_ok=False)
    detector, report = detector_for(plan), {"clips": {}}
    for name, spec in plan["sources"].items():
        folder = target / name
        folder.mkdir()
        frames = list(range(spec["start"], spec["stop"], plan["sample_step"]))
        config, field, baseline = context(name, spec, frames)
        reuse = (
            OUT / "calibration/trained-raw.jsonl" if name == plan["calibration_source"] else None
        )
        raw = source_batches(spec, frames, detector, folder / "trained-raw.jsonl", reuse=reuse)
        truth = truth_for(spec["labels"], frames)
        metrics = {"baseline": score(baseline, truth)}
        for strategy, threshold in selected.items():
            metrics[strategy] = score(
                candidate_batches(raw, baseline, config, field, threshold, strategy), truth
            )
        report["clips"][name] = metrics
        print(name, metrics, flush=True)
    passing = []
    for strategy in selected:
        values = list(report["clips"].values())
        if all(
            v[strategy]["TP"] >= 0.99 * v["baseline"]["TP"]
            and v[strategy]["FP"] <= 1.05 * v["baseline"]["FP"]
            for v in values
        ) and sum(v[strategy]["TP"] for v in values) >= 1.01 * sum(
            v["baseline"]["TP"] for v in values
        ):
            passing.append(strategy)
    chosen = max(
        passing,
        key=lambda s: (
            sum(c[s]["TP"] for c in report["clips"].values()),
            -sum(c[s]["FP"] for c in report["clips"].values()),
            s == "replacement",
        ),
        default=None,
    )
    report.update(selected_for_dense=chosen, operating_points=selected, default_changed=False)
    write_json(target / "comparison.json", report)
    print("DENSE CANDIDATE", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "calibrate", "static"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        plan = check_plan()
        calibrate(plan) if stage == "calibrate" else static(plan)
