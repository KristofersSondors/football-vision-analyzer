"""Compare frozen ball predictions on a versioned, user-corrected validation copy.

Never mutates the original Chelsea labels, predictions, or training data.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "data/processed/football-ball-partial-contact-100-experiment-v1/valid/_annotations.coco.json"
AUDIT = ROOT / "data/annotations/chelsea-partial-validation-audit-20260929"
OUT = ROOT / "outputs/training-experiments/partial-contact-100/chelsea-adjudicated-v1"
PREDICTIONS = {
    "incumbent": ROOT / "outputs/training-experiments/partial-contact-100/incumbent-threshold-sweep/predictions.coco.json",
    "candidate": ROOT / "outputs/training-experiments/partial-contact-100/candidate-threshold-sweep/predictions.coco.json",
}
THRESHOLDS = (0.15, 0.25, 0.35, 0.5, 0.65, 0.74)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    reviewed = json.loads((AUDIT / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
    source = json.loads((AUDIT / "audit-ledger.json").read_text(encoding="utf-8"))
    original_source_sha = sha256_file(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
    if source["source_annotations_sha256"] != original_source_sha:
        raise ValueError("Original validation labels changed since audit staging")
    by_original_id = {int(row["image_id"]): row for row in original["annotations"]}
    by_audit_id = {int(row["image_id"]): row for row in reviewed["annotations"]}
    changes = []
    corrected = copy.deepcopy(original)
    corrected_annotations = {int(row["image_id"]): row for row in corrected["annotations"]}
    for image in reviewed["images"]:
        audit_id = int(image["id"])
        original_id = int(image["original_validation_image_id"])
        old_image = next(row for row in corrected["images"] if int(row["id"]) == original_id)
        new_visibility = image["ball_visibility"]
        if new_visibility != old_image["ball_visibility"]:
            raise ValueError("Visibility changed; this script expects box-only corrections")
        old = by_original_id[original_id]
        new = by_audit_id[audit_id]
        if list(old["bbox"]) != list(new["bbox"]):
            corrected_annotations[original_id]["bbox"] = list(new["bbox"])
            corrected_annotations[original_id]["area"] = float(new["bbox"][2] * new["bbox"][3])
            changes.append({"original_image_id": original_id, "audit_image_id": audit_id,
                            "source_frame_index": image["source_frame_index"],
                            "old_bbox": old["bbox"], "new_bbox": new["bbox"]})
    if len(changes) != 2 or {row["source_frame_index"] for row in changes} != {70, 495}:
        raise ValueError(f"Unexpected correction set: {changes}")
    corrected.setdefault("info", {})["annotation_status"] = "reviewed_adjudicated_copy"
    corrected["info"]["original_validation_sha256"] = sha256_file(ORIGINAL)
    corrected["info"]["partial_audit_export_sha256"] = sha256_file(AUDIT / "annotations.reviewed.coco.json")
    corrected["info"]["training_admitted"] = False
    OUT.mkdir(parents=True)
    _write_json_atomic(OUT / "_annotations.coco.json", corrected)
    results = {}
    for name, path in PREDICTIONS.items():
        predictions = json.loads(path.read_text(encoding="utf-8"))
        report = evaluate_ball_predictions(corrected, predictions, thresholds=THRESHOLDS,
                                           iou_threshold=0.5)
        results[name] = {"prediction_sha256": sha256_file(path), "report": report}
    _write_json_atomic(OUT / "comparison.json", {
        "purpose": "Validation-only sensitivity check on two corrected ball boxes",
        "original_validation_sha256": sha256_file(ORIGINAL),
        "adjudicated_validation_sha256": sha256_file(OUT / "_annotations.coco.json"),
        "training_admitted": False,
        "original_validation_unchanged": True,
        "changes": changes,
        "results": results,
    })
    summary = {}
    for name, value in results.items():
        report = value["report"]
        fixed = next(row for row in report["threshold_sweep"]
                     if row["confidence_threshold"] == 0.74)
        summary[name] = {"best_threshold": report["best_threshold"],
                         "best_f1": report["best"]["f1"],
                         "fixed_0_74_tp": fixed["true_positives"],
                         "fixed_0_74_fp": fixed["false_positives"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
