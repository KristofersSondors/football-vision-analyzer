"""Wait for local training, then compare incumbent/candidate on fixed validation.

This never uses test data and never changes the production checkpoint.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "models/checkpoints/rfdetr-small-mettarfs-assistant-118-v1"
RUN = TRAIN_DIR / "run-manifest.json"
OUT = ROOT / "outputs/training-experiments/mettarfs-assistant-118-v1"
DATASET = ROOT / "data/processed/football-ball-mettarfs-assistant-118-v1"
INCUMBENT = ROOT / "models/checkpoints/rfdetr-small-football-ball-v3-dev-896/checkpoint_final_epoch_9.pth"


def _write_status(**fields) -> None:
    _write_json_atomic(OUT / "comparison-status.json", dict(
        training_experiment="mettarfs-assistant-118-v1", production_changed=False,
        test_data_read=False, **fields))


def _evaluate(name: str, checkpoint: Path) -> dict:
    target = OUT / name
    command = [sys.executable, "scripts/evaluate_ball_detector.py", "--config",
               "configs/chelsea-trained-ball-v3-validation.json", "--dataset-dir",
               str(DATASET), "--output-dir", str(target), "--checkpoint", str(checkpoint),
               "--resolution", "896", "--thresholds", "0.74", "--iou-threshold", "0.5",
               "--split", "valid"]
    with (OUT / f"{name}-evaluation.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{name} evaluation failed with code {result.returncode}")
    report = json.loads((target / "report.json").read_text(encoding="utf-8"))
    return report


def main() -> None:
    if OUT.exists():
        raise FileExistsError("Comparison output already exists; refusing to overwrite")
    OUT.mkdir(parents=True)
    deadline = time.monotonic() + 4 * 3600
    _write_status(status="waiting_for_training")
    while True:
        run = json.loads(RUN.read_text(encoding="utf-8")) if RUN.exists() else {}
        status = run.get("status")
        if status == "completed":
            break
        if status in {"failed", "interrupted"}:
            _write_status(status="training_failed", training_status=status)
            return
        if time.monotonic() > deadline:
            _write_status(status="timed_out", training_status=status)
            return
        time.sleep(30)
    checkpoint = next((path for path in (
        TRAIN_DIR / "checkpoint_best_total.pth",
        TRAIN_DIR / "checkpoint_final_epoch_2.pth") if path.is_file()), None)
    if checkpoint is None:
        _write_status(status="missing_candidate_checkpoint")
        return
    try:
        _write_status(status="evaluating_incumbent", candidate_checkpoint=str(checkpoint))
        incumbent = _evaluate("incumbent", INCUMBENT)
        _write_status(status="evaluating_candidate", candidate_checkpoint=str(checkpoint))
        candidate = _evaluate("candidate", checkpoint)
        if incumbent["annotation_sha256"] != candidate["annotation_sha256"]:
            raise ValueError("Validation annotations changed between evaluations")
        old, new = incumbent["best"], candidate["best"]
        old_partial = old["recall_by_ball_visibility"]["visible_partial"]["true_positives"]
        new_partial = new["recall_by_ball_visibility"]["visible_partial"]["true_positives"]
        not_worse = (new["true_positives"] >= old["true_positives"] and
                     new["false_positives"] <= old["false_positives"] and
                     new_partial >= old_partial)
        strictly_better = (new["true_positives"] > old["true_positives"] or
                           new["false_positives"] < old["false_positives"] or
                           new_partial > old_partial)
        comparison = dict(
            status="completed", validation_annotation_sha256=incumbent["annotation_sha256"],
            incumbent_checkpoint_sha256=sha256_file(INCUMBENT),
            candidate_checkpoint_sha256=sha256_file(checkpoint),
            incumbent={key: old[key] for key in ("true_positives", "false_positives", "false_negatives", "f1")},
            candidate={key: new[key] for key in ("true_positives", "false_positives", "false_negatives", "f1")},
            partial_true_positives={"incumbent": old_partial, "candidate": new_partial},
            guardrail_passed=not_worse and strictly_better, production_changed=False,
            human_approved_labels=False, test_data_read=False,
            note="Passing the guardrail does not authorize automatic promotion; assistant-screened labels need further spot checks.")
        _write_json_atomic(OUT / "comparison.json", comparison)
        _write_status(status="completed", guardrail_passed=comparison["guardrail_passed"],
                      comparison_file=str(OUT / "comparison.json"))
        print(json.dumps(comparison, indent=2), flush=True)
    except BaseException as exc:
        _write_status(status="evaluation_failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
