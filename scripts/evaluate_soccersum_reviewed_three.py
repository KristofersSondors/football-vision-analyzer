"""Export user corrections and audit active-ball selection; never admit training data."""

import json
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/soccersum-missing-ball-review-3-v1"
OUT = ROOT / "outputs/soccersum-external-audit-v1/reviewed-three-v1"
PREDICTIONS = ROOT / "outputs/training-experiments/approved-crop-verifier-paint-v2/soccersum2022-2023-evaluation500.guarded.json"


def main():
    store = BallAnnotationReviewStore(BATCH)
    if not store.progress()["can_finalize"]:
        raise ValueError("Human review must be complete")
    OUT.mkdir(exist_ok=False)
    export = OUT / "active-ball.reviewed.coco.json"
    store.finalize(export)
    coco = json.loads(export.read_text(encoding="utf-8"))
    coco["info"].update(
        annotation_target="active_match_ball",
        training_admitted=False,
        generic_ball_detector_negative_export_allowed=False,
        warning="No active ball in view does not mean no physical football: spare balls may be visible. Evaluation-only, not detector training negatives.",
    )
    _write_json_atomic(export, coco)
    ids = {im["id"] for im in coco["images"]}
    predictions = [
        p for p in json.loads(PREDICTIONS.read_text(encoding="utf-8"))
        if p["image_id"] in ids
    ]
    _write_json_atomic(OUT / "predictions.json", predictions)
    report = evaluate_ball_predictions(coco, predictions, thresholds=[0.5])
    _write_json_atomic(OUT / "evaluation.json", report)
    _write_json_atomic(OUT / "provenance.json", {
        "review_state_sha256": sha256_file(BATCH / "review-state.json"),
        "predictions_source_sha256": sha256_file(PREDICTIONS),
        "reviewed_export_sha256": sha256_file(export),
        "training_changed": False,
        "production_defaults_changed": False,
        "development_only": True,
        "note": "Three targeted corrections, not a representative accuracy estimate. Generic ball proposals are assessed against active-ball intent; spare-ball mismatches are selection errors, not proof of object detector errors.",
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
