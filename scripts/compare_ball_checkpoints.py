"""Run a matched, validation-only resolution comparison in fresh subprocesses."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from football_vision.pipeline import sha256_file


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    best = report["best"]
    return {
        key: best[key]
        for key in (
            "true_positives", "false_positives", "false_negatives", "precision",
            "recall", "f1", "center_error", "recall_by_ball_visibility",
        )
    }


def compare(args: argparse.Namespace) -> dict[str, Any]:
    project = Path(__file__).resolve().parents[1]
    checkpoints = {"incumbent": args.incumbent.resolve(), "candidate": args.candidate.resolve()}
    hashes = {key: sha256_file(path) for key, path in checkpoints.items()}
    training = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    if training["status"] != "completed":
        raise ValueError("Candidate training must finish before comparison")
    if not checkpoints["candidate"].is_relative_to(args.training_manifest.resolve().parent):
        raise ValueError("Candidate must belong to the completed training run")
    candidate_relative = checkpoints["candidate"].relative_to(
        args.training_manifest.resolve().parent
    ).as_posix()
    if not any(
        item.get("relative_path") == candidate_relative
        and item.get("sha256") == hashes["candidate"]
        for item in training.get("checkpoints", [])
    ):
        raise ValueError("Candidate checksum is not frozen in the completed run manifest")
    if not 0 < args.threshold < 1:
        raise ValueError("threshold must be between zero and one")
    if len(set(args.resolutions)) != len(args.resolutions):
        raise ValueError("Comparison resolutions must be unique")
    if any(value < 32 or value % 32 for value in args.resolutions):
        raise ValueError("Comparison resolutions must be positive multiples of 32")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "comparison.json"
    manifest: dict[str, Any] = {
        "status": "running", "created_at": datetime.now(UTC).isoformat(),
        "purpose": "matched validation comparison; no test access or automatic promotion",
        "config": str(args.config.resolve()), "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "training_manifest_sha256": sha256_file(args.training_manifest),
        "checkpoint_hashes": hashes, "threshold": args.threshold,
        "resolutions": args.resolutions, "results": [],
    }
    _write(manifest_path, manifest)
    annotation_hash = None
    try:
        for name, checkpoint in checkpoints.items():
            for resolution in args.resolutions:
                destination = output / f"{name}-{resolution}"
                command = [
                    sys.executable, "-B", str(project / "scripts/evaluate_ball_detector.py"),
                    "--config", str(args.config.resolve()),
                    "--dataset-dir", str(args.dataset_dir.resolve()),
                    "--output-dir", str(destination), "--checkpoint", str(checkpoint),
                    "--resolution", str(resolution), "--split", "valid",
                    "--thresholds", str(args.threshold),
                ]
                print(f"Evaluating {name} at {resolution}px / {args.threshold}", flush=True)
                subprocess.run(command, cwd=project, check=True)
                report_path = destination / "report.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if (report["split"] != "valid"
                        or report["model"]["checkpoint_sha256"] != hashes[name]
                        or report["model"]["prediction_source"] != "model_inference"
                        or report["best_threshold"] != args.threshold):
                    raise ValueError("Evaluation provenance does not match the comparison")
                if annotation_hash is None:
                    annotation_hash = report["annotation_sha256"]
                elif annotation_hash != report["annotation_sha256"]:
                    raise ValueError("Validation annotations changed during comparison")
                manifest["results"].append({
                    "checkpoint": name, "resolution": resolution,
                    "report": str(report_path), "report_sha256": sha256_file(report_path),
                    **_summary(report),
                })
                _write(manifest_path, manifest)
        if hashes != {key: sha256_file(path) for key, path in checkpoints.items()}:
            raise ValueError("Checkpoint changed during comparison")
        manifest.update({
            "status": "completed", "annotation_sha256": annotation_hash,
            "completed_at": datetime.now(UTC).isoformat(),
        })
    except Exception as exc:
        manifest.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        _write(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.74)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[896, 1024])
    args = parser.parse_args()
    result = compare(args)
    print(json.dumps({"status": result["status"], "results": result["results"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
