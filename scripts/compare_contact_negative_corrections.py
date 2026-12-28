"""Fixed-point Chelsea validation for the three-label correction candidate.

Watford remains untouched; this is a development comparison, not an external
generalization claim or automatic production promotion.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "outputs/training-experiments/diverse-partial-clean-35/baseline/report.json"
DATASET = ROOT / "data/processed/football-ball-contact-negative-corrections-3-v1"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-negative-corrections-3-v2/checkpoint_best_total.pth"
TRAIN_MANIFEST = CHECKPOINT.parent / "run-manifest.json"
OUT = ROOT / "outputs/training-experiments/contact-negative-corrections-3-v2"


def main() -> None:
    if OUT.exists():
        raise FileExistsError("Candidate comparison already exists; never overwrite it")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Candidate training checkpoint is not finished")
    manifest = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Training run is not complete")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    if (baseline["model"]["checkpoint_sha256"] !=
            "0295f9ff5b46ceb49863a5e5ab647667538eb0478c7bafbce1ec0d53a1adaa2a"
            or baseline["annotation_sha256"] != sha256_file(
                DATASET / "valid/_annotations.coco.json")
            or baseline["best_threshold"] != 0.74):
        raise ValueError("Baseline or Chelsea validation no longer matches")
    OUT.mkdir(parents=True)
    command = [
        sys.executable, "-u", "scripts/evaluate_ball_detector.py",
        "--config", str(ROOT / "configs/chelsea-trained-ball-validation.json"),
        "--dataset-dir", str(DATASET), "--output-dir", str(OUT / "candidate"),
        "--checkpoint", str(CHECKPOINT), "--resolution", "896",
        "--thresholds", "0.74", "--iou-threshold", "0.5", "--split", "valid",
    ]
    with (OUT / "candidate.log").open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=ROOT, stdout=handle,
                       stderr=subprocess.STDOUT, check=True)
    candidate = json.loads((OUT / "candidate/report.json").read_text(encoding="utf-8"))
    if (candidate["annotation_sha256"] != baseline["annotation_sha256"]
            or candidate["best_threshold"] != 0.74
            or candidate["model"]["checkpoint_sha256"] != sha256_file(CHECKPOINT)):
        raise ValueError("Candidate did not use the frozen comparison settings")
    a, b = baseline["best"], candidate["best"]
    partial_a = a["recall_by_ball_visibility"]["visible_partial"]
    partial_b = b["recall_by_ball_visibility"]["visible_partial"]
    gate = (b["f1"] > a["f1"]
            and partial_b["true_positives"] > partial_a["true_positives"]
            and b["false_positives"] <= a["false_positives"])
    _write_json_atomic(OUT / "comparison.json", {
        "status": "completed_development_validation",
        "original_checkpoint_sha256": a.get("checkpoint_sha256", baseline["model"]["checkpoint_sha256"]),
        "candidate_checkpoint_sha256": sha256_file(CHECKPOINT),
        "chelsea_annotations_sha256": candidate["annotation_sha256"],
        "confidence_threshold": 0.74,
        "baseline": a,
        "candidate": b,
        "delta": {key: b[key] - a[key] for key in
                  ("true_positives", "false_positives", "false_negatives", "f1")},
        "passes_development_gate": gate,
        "production_changed": False,
        "watford_used_for_selection": False,
        "limitations": "Chelsea has been repeatedly used for development; a fresh held-out match is needed before any promotion.",
    })
    print(f"Chelsea fixed 0.74: incumbent F1 {a['f1']:.4f}, candidate F1 {b['f1']:.4f}; gate={gate}")


if __name__ == "__main__":
    main()
