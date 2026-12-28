"""Verify reusable frozen recovery against the independently cached screen."""

import json
from collections import defaultdict

from probe_goal_agreement import DATA, OUT, ROOT, load

from football_vision.detection.confirmed_recovery import confirmed_ball_recovery
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    coco = json.loads(DATA.read_text())
    primary = load(
        ROOT
        / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
    )
    zoom = load(OUT / "focused-external-tiled-896/predictions.coco.json")
    full = load(OUT / "focused-external-1280/predictions.coco.json")
    independent = load(
        ROOT
        / "outputs/training-experiments/hf-clip-group-v1/candidate-external-896-sweep/predictions.coco.json"
    )
    allowed_boxes = json.loads((OUT / "pitch-gate-allowed-boxes.json").read_text())
    groups = defaultdict(list)
    for im in coco["images"]:
        groups[im["file_name"].split("-")[2].split("_")[0]].append(im)
    selected = []
    for images in groups.values():
        images.sort(key=lambda im: im["source_frame_index"])
        streams = [
            {im["source_frame_index"]: data[im["id"]] for im in images}
            for data in [primary, zoom, full, independent]
        ]
        allowed = {
            im["source_frame_index"]: {tuple(box) for box in allowed_boxes[str(im["id"])]}
            for im in images
        }
        selected.extend(
            confirmed_ball_recovery(
                *streams, allowed, frame_indices=[im["source_frame_index"] for im in images]
            )
        )
    baseline = [p for ps in primary.values() for p in ps if p["score"] >= 0.5]
    baseline_metrics = evaluate_ball_predictions(
        coco, baseline, thresholds=[0.01], iou_threshold=0.5
    )["best"]
    metrics = evaluate_ball_predictions(coco, selected, thresholds=[0.01], iou_threshold=0.5)[
        "best"
    ]
    report = {
        "development_only": True,
        "production_changed": False,
        "selection": {
            "primary_confidence": 0.5,
            "zoom_confidence": 0.6,
            "confirmation_confidence": 0.05,
            "confirmation_iou": 0.25,
            "temporal_radius_frames": 1,
            "temporal_max_box_scales": 2,
            "original_scores_preserved": True,
            "scoring_floor_note": "0.01 scores already-selected observations; it is not the detector operating threshold.",
        },
        "policy_sha256": sha256_file(ROOT / "src/football_vision/detection/confirmed_recovery.py"),
        "annotation_sha256": sha256_file(DATA),
        "baseline": baseline_metrics,
        "candidate": metrics,
        "recall_gain_percentage_points": 100 * (metrics["recall"] - baseline_metrics["recall"]),
        "goal_development_gate_passed": (
            metrics["true_positives"] >= 129 and metrics["false_positives"] <= 9
        ),
        "limitations": [
            "Reused positive-only development benchmark; not a final independent test.",
            "243 published boxes visually inspected in crops, not user-approved ground truth.",
            "Recovery thresholds selected on this benchmark; continuous-video check required.",
        ],
    }
    _write_json_atomic(OUT / "frozen-policy-verification.json", report)
    _write_json_atomic(OUT / "frozen-policy.predictions.json", selected)
    print(
        json.dumps(
            {
                "tp": metrics["true_positives"],
                "fp": metrics["false_positives"],
                "recall_gain": report["recall_gain_percentage_points"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
