"""Compare an isolated ball checkpoint with the incumbent on frozen Chelsea valid.

This development screen never touches Watford or changes the production model.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "outputs/training-experiments/diverse-partial-clean-35/baseline/report.json"
INCUMBENT_SHA = "0295f9ff5b46ceb49863a5e5ab647667538eb0478c7bafbce1ec0d53a1adaa2a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, checkpoint, output = (path.resolve() for path in
                                   (args.dataset, args.checkpoint, args.output))
    if output.exists():
        raise FileExistsError("Comparison output already exists; do not overwrite it")
    if not checkpoint.is_file():
        raise FileNotFoundError("Candidate checkpoint is missing")
    manifest = json.loads((checkpoint.parent / "run-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError("Candidate training has not completed")
    resolved = manifest["resolved_config"]
    if (Path(resolved["dataset_dir"]).resolve() != dataset
            or Path(resolved["output_dir"]).resolve() != checkpoint.parent
            or resolved.get("run_test") is not False):
        raise ValueError("Candidate manifest does not match dataset or checkpoint")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    truth_sha = sha256_file(dataset / "valid/_annotations.coco.json")
    if (baseline["model"]["checkpoint_sha256"] != INCUMBENT_SHA
            or baseline["annotation_sha256"] != truth_sha
            or baseline["best_threshold"] != 0.74):
        raise ValueError("Incumbent or validation labels differ from frozen baseline")
    output.mkdir(parents=True)
    command = [sys.executable, "-u", "scripts/evaluate_ball_detector.py",
               "--config", str(ROOT / "configs/chelsea-trained-ball-validation.json"),
               "--dataset-dir", str(dataset), "--output-dir", str(output / "candidate"),
               "--checkpoint", str(checkpoint), "--resolution", "896",
               "--thresholds", "0.74", "--iou-threshold", "0.5", "--split", "valid"]
    with (output / "candidate.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    candidate = json.loads((output / "candidate/report.json").read_text(encoding="utf-8"))
    if (candidate["annotation_sha256"] != truth_sha
            or candidate["best_threshold"] != 0.74
            or candidate["model"]["checkpoint_sha256"] != sha256_file(checkpoint)):
        raise ValueError("Candidate evaluation settings differ from frozen comparison")
    before, after = baseline["best"], candidate["best"]
    partial_before = before["recall_by_ball_visibility"]["visible_partial"]
    partial_after = after["recall_by_ball_visibility"]["visible_partial"]
    gate = (after["f1"] > before["f1"]
            and partial_after["true_positives"] > partial_before["true_positives"]
            and after["false_positives"] <= before["false_positives"])
    _write_json_atomic(output / "comparison.json", {
        "status": "completed_development_validation",
        "incumbent_checkpoint_sha256": INCUMBENT_SHA,
        "candidate_checkpoint_sha256": sha256_file(checkpoint),
        "chelsea_annotations_sha256": truth_sha,
        "confidence_threshold": 0.74,
        "baseline": before, "candidate": after,
        "delta": {key: after[key] - before[key] for key in
                  ("true_positives", "false_positives", "false_negatives", "f1")},
        "passes_development_gate": gate,
        "production_changed": False,
        "watford_used_for_selection": False,
        "limitations": "Chelsea is repeatedly used for development. A fresh held-out match is required before promotion."})
    print(f"Chelsea 0.74: incumbent TP/FP/FN {before['true_positives']}/{before['false_positives']}/{before['false_negatives']}; "
          f"candidate {after['true_positives']}/{after['false_positives']}/{after['false_negatives']}; "
          f"partial TP {partial_before['true_positives']} to {partial_after['true_positives']}; gate={gate}")


if __name__ == "__main__":
    main()
