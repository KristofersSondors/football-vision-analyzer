"""Compare the approved focused candidate at identical external operating points."""

import json
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BASELINE = (
    ROOT / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/report.json"
)
CANDIDATE = (
    ROOT / "outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/report.json"
)


def main():
    before = json.loads(BASELINE.read_text())
    after = json.loads(CANDIDATE.read_text())
    for key in ("annotation_sha256", "dataset", "evaluation_protocol", "split"):
        if before[key] != after[key]:
            raise ValueError(f"Evaluation mismatch: {key}")
    for key in ("inference_resolution", "nms_iou_threshold"):
        if before["model"][key] != after["model"][key]:
            raise ValueError(f"Inference mismatch: {key}")
    old_settings = before["model"]["configured_detector"]
    new_settings = after["model"]["configured_detector"]
    for key in old_settings:
        if key != "checkpoint_path" and old_settings[key] != new_settings.get(key):
            raise ValueError(f"Detector mismatch: {key}")
    rows = []
    for threshold in (0.3, 0.4, 0.5, 0.74):
        old = next(r for r in before["threshold_sweep"] if r["confidence_threshold"] == threshold)
        new = next(r for r in after["threshold_sweep"] if r["confidence_threshold"] == threshold)
        fields = (
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
        )
        rows.append(
            {
                "threshold": threshold,
                "baseline": {k: old[k] for k in fields},
                "candidate": {k: new[k] for k in fields},
                "delta": {k: new[k] - old[k] for k in fields},
            }
        )
    fixed = next(r for r in rows if r["threshold"] == 0.5)
    passed = fixed["delta"]["false_negatives"] < 0 and fixed["delta"]["false_positives"] <= 0
    report = {
        "status": "external_development_comparison_complete",
        "baseline_report_sha256": sha256_file(BASELINE),
        "candidate_report_sha256": sha256_file(CANDIDATE),
        "baseline_checkpoint_sha256": before["model"]["checkpoint_sha256"],
        "candidate_checkpoint_sha256": after["model"]["checkpoint_sha256"],
        "images": after["dataset"]["images"],
        "matched_protocol": True,
        "fixed_threshold_comparisons": rows,
        "baseline_sweep_best": {"threshold": before["best_threshold"], "scores": before["best"]},
        "candidate_sweep_best": {"threshold": after["best_threshold"], "scores": after["best"]},
        "passes_fewer_misses_without_extra_false_positives_at_050": passed,
        "production_model_changed": False,
        "limitations": "243 external development frames with published labels and no negative frames. Repeated development use; not a final independent match test. Partial-ball and continuous tracking improvements are not measured here.",
    }
    _write_json_atomic(CANDIDATE.parent.parent / "external-comparison.json", report)
    print(
        json.dumps(
            {
                "images": report["images"],
                "fixed_050": fixed,
                "baseline_best_f1": before["best"]["f1"],
                "candidate_best_f1": after["best"]["f1"],
                "passes_gate": passed,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
