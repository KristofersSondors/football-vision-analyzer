"""Run a local candidate experiment and fixed-protocol comparison; never deploy."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from football_vision.training.integrity import sha256_file


def compare_reports(baseline: dict, candidate: dict) -> dict:
    if (
        baseline["annotation_sha256"] != candidate["annotation_sha256"]
        or baseline["dataset"] != candidate["dataset"]
        or baseline["evaluation_protocol"] != candidate["evaluation_protocol"]
        or baseline["best_threshold"] != candidate["best_threshold"]
        or baseline["model"]["inference_resolution"] != candidate["model"]["inference_resolution"]
        or baseline["model"]["nms_iou_threshold"] != candidate["model"]["nms_iou_threshold"]
        or baseline["split"] != "valid"
        or candidate["split"] != "valid"
    ):
        raise ValueError("Comparison reports do not share a validation protocol")
    old, new = baseline["best"], candidate["best"]
    better = (
        new["false_negatives"] < old["false_negatives"]
        and new["false_positives"] <= old["false_positives"]
    )
    return {
        "baseline": old,
        "candidate": new,
        "delta": {
            key: new[key] - old[key]
            for key in ("true_positives", "false_positives", "false_negatives", "f1")
        },
        "passes_fixed_threshold_gate": better,
        "production_model_changed": False,
        "recommendation": "Candidate merits fresh-footage tracking evaluation; do not deploy yet"
        if better
        else "Do not promote candidate; it did not reduce misses without increasing false detections versus the evaluated baseline",
        "limitations": "Chelsea is repeatedly used development validation, not an independent final test.",
    }


def run(config_path: Path, pipeline_path: Path, output: Path):
    project = Path(__file__).resolve().parents[1]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("run_test") or config.get("resume"):
        raise ValueError("Candidate comparison is development-only and must use a fresh run")
    checkpoint_dir = project / config["output_dir"]
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise ValueError("Candidate checkpoint directory is already populated")
    output.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "running",
        "phase": "preflight",
        "started_at": datetime.now(UTC).isoformat(),
        "config": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "pipeline_sha256": sha256_file(pipeline_path),
        "production_model_changed": False,
    }

    def save():
        temporary = output / "experiment-status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "experiment-status.json")

    def step(name, command):
        state["phase"] = name
        save()
        print(name, flush=True)
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-u", *command],
                cwd=project,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    train = ["scripts/train_rfdetr.py", "--config", str(config_path.resolve())]
    evaluate = [
        "scripts/evaluate_ball_detector.py",
        "--config",
        str(pipeline_path.resolve()),
        "--dataset-dir",
        config["dataset_dir"],
        "--resolution",
        str(config["resolution"]),
        "--thresholds",
        "0.74",
        "--iou-threshold",
        "0.5",
        "--split",
        "valid",
    ]
    try:
        step("preflight", [*train, "--validate-only"])
        step(
            "baseline-evaluation",
            [
                *evaluate,
                "--checkpoint",
                config["initial_checkpoint"],
                "--output-dir",
                str((output / "baseline").resolve()),
            ],
        )
        step("training", train)
        # Fail closed if corrections or frozen dataset changed during the long run.
        step("post-training-integrity", [*train, "--validate-only"])
        candidate = checkpoint_dir / "checkpoint_best_total.pth"
        if not candidate.is_file():
            raise ValueError("Training did not export the expected best-validation checkpoint")
        step(
            "candidate-evaluation",
            [
                *evaluate,
                "--checkpoint",
                str(candidate.resolve()),
                "--output-dir",
                str((output / "candidate").resolve()),
            ],
        )
        if (
            sha256_file(config_path) != state["config_sha256"]
            or sha256_file(pipeline_path) != state["pipeline_sha256"]
        ):
            raise ValueError("Experiment settings changed during execution")
        baseline = json.loads((output / "baseline/report.json").read_text(encoding="utf-8"))
        challenger = json.loads((output / "candidate/report.json").read_text(encoding="utf-8"))
        report = compare_reports(baseline, challenger)
        report.update(
            candidate_checkpoint=str(candidate.resolve()),
            candidate_sha256=sha256_file(candidate),
            baseline_sha256=config["initial_checkpoint_sha256"],
        )
        (output / "comparison.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        state.update(
            status="completed",
            phase="comparison-complete",
            completed_at=datetime.now(UTC).isoformat(),
        )
    except BaseException as exc:
        state.update(status="failed", error=str(exc), failed_at=datetime.now(UTC).isoformat())
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.pipeline, args.output)
