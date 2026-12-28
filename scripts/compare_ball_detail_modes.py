"""Compare fixed-checkpoint ball inference modes on adjudicated validation labels."""

from __future__ import annotations

import json
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/training-experiments/partial-contact-100"
COCO = BASE / "chelsea-adjudicated-v1/_annotations.coco.json"
MODES = {
    "full_896": BASE / "incumbent-threshold-sweep/predictions.coco.json",
    "full_1280": BASE / "incumbent-1280/predictions.coco.json",
    "tiled_896": BASE / "incumbent-tiled-896/predictions.coco.json",
}
THRESHOLDS = (0.74, 0.78, 0.82, 0.86, 0.90)


def main() -> None:
    coco = json.loads(COCO.read_text(encoding="utf-8"))
    results = {}
    for name, path in MODES.items():
        predictions = json.loads(path.read_text(encoding="utf-8"))
        report = evaluate_ball_predictions(coco, predictions, thresholds=THRESHOLDS,
                                           iou_threshold=0.5)
        results[name] = {"predictions_sha256": sha256_file(path), "report": report}
    _write_json_atomic(BASE / "detail-mode-comparison.json", {
        "purpose": "Development-only comparison; no model or production threshold promotion",
        "validation_annotations_sha256": sha256_file(COCO),
        "same_checkpoint": "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth",
        "test_split_read": False,
        "thresholds": list(THRESHOLDS),
        "results": results,
        "limitations": "Chelsea has only 140 images and 3 negatives. Tiled inference costs additional compute. Repeated tuning on this split cannot prove new-match generalization.",
    })
    for name, value in results.items():
        report = value["report"]
        row = report["best"]
        fixed = next(item for item in report["threshold_sweep"]
                     if item["confidence_threshold"] == 0.74)
        print(f"{name}: fixed TP={fixed['true_positives']} FP={fixed['false_positives']} "
              f"partial={fixed['recall_by_ball_visibility']['visible_partial']['true_positives']}/17; "
              f"best tested threshold={report['best_threshold']} TP={row['true_positives']} "
              f"FP={row['false_positives']} F1={row['f1']:.4f}")


if __name__ == "__main__":
    main()
