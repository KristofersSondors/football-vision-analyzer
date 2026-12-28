"""Correct only the reused low-score-cache read; preserve every frozen cutoff/result."""

import json
from pathlib import Path

from benchmark_native_player_details import ROOT, truth_for
from calibrate_player_detector import OUT, candidate_batches, check_plan, context, score, write_json

from football_vision.common.detection_cache import read_detection_batches
from football_vision.pipeline import sha256_file


def main():
    plan = check_plan()
    selected = json.loads((OUT / "calibration/comparison.json").read_text())["selected"]
    selected = {s: t for s, t in selected.items() if t is not None}
    target = OUT / "static-corrected-v2"
    target.mkdir(exist_ok=False)
    report = {"clips": {}, "cache_receipts": {}}
    for name, spec in plan["sources"].items():
        source = (
            OUT / "calibration/trained-raw.jsonl"
            if name == plan["calibration_source"]
            else OUT / "static" / name / "trained-raw.jsonl"
        )
        raw = read_detection_batches(source)
        frames = list(range(spec["start"], spec["stop"], plan["sample_step"]))
        if list(raw) != frames:
            raise ValueError("Source cache does not match declared calibration/transfer frames")
        config, field, baseline = context(name, spec, frames)
        truth = truth_for(spec["labels"], frames)
        metrics = {"baseline": score(baseline, truth)}
        for strategy, threshold in selected.items():
            metrics[strategy] = score(
                candidate_batches(raw, baseline, config, field, threshold, strategy), truth
            )
        report["clips"][name] = metrics
        report["cache_receipts"][name] = {
            "path": str(source),
            "sha256": sha256_file(source),
            "observations_below_old_hidden_cutoff": sum(
                d.confidence < 0.35 for b in raw.values() for d in b
            ),
        }
        print(name, metrics, flush=True)
    passing = []
    for strategy in selected:
        clips = list(report["clips"].values())
        if all(
            c[strategy]["TP"] >= 0.99 * c["baseline"]["TP"]
            and c[strategy]["FP"] <= 1.05 * c["baseline"]["FP"]
            for c in clips
        ) and sum(c[strategy]["TP"] for c in clips) >= 1.01 * sum(
            c["baseline"]["TP"] for c in clips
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
    report.update(
        operating_points=selected,
        selected_for_dense=chosen,
        default_changed=False,
        repair="The old fixed-.35 loader in the reused source helper dropped low-score day rows. "
        "Calibration used fresh rows and was valid; transfer day reuse was not. "
        "Replay uses all original .05 rows, unchanged selected cutoffs and metrics. "
        "Original incorrect static results remain preserved, no extra neural inference.",
        source_sha256={
            str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
            for p in [Path(__file__), ROOT / "src/football_vision/common/detection_cache.py"]
        },
    )
    write_json(target / "comparison.json", report)
    print("CORRECTED DENSE CANDIDATE", chosen, flush=True)


if __name__ == "__main__":
    main()
