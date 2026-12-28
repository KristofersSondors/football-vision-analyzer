"""Predeclared validation-only operating point calibration, never long-test tuning."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
from expanded_player_detector import OUT, ROOT, plan, write
from scipy.optimize import linear_sum_assignment

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.pipeline import sha256_file
from football_vision.training.expanded_players import bbox_iou_matrix


def prepare():
    plan()
    if (OUT / "candidate.json").exists():
        raise ValueError("Declare calibration before seeing trained results")
    write(
        OUT / "operating-point-plan.json",
        {
            "thresholds": [0.15, 0.25, 0.35, 0.5],
            "baseline_threshold": 0.35,
            "source": "The existing 118575 crop-validation partition only, not either long evaluation.",
            "selection": "Maximise F1 among thresholds with per-crop aggregate precision >=95% of baseline and recall >=99% of baseline. Ties higher precision then higher threshold. If none passes, retain .35 and report failure. Tracker birth/high threshold stays .35; lower-score boxes can only enter its continuation stage.",
            "amendment": "Pre-fit addendum to the original fixed-.35 operating point, declared before training/model results. Checkpoint selection still best crop-validation AP50:95. No threshold or checkpoint selection on long sequences or prospective132831.",
            "script_sha256": sha256_file(Path(__file__)),
        },
    )


def run():
    record = json.loads((OUT / "operating-point-plan.json").read_text())
    if sha256_file(Path(__file__)) != record["script_sha256"]:
        raise ValueError("Calibration changed after declaration")
    candidate = json.loads((OUT / "candidate.json").read_text())
    if sha256_file(Path(candidate["checkpoint"])) != candidate["sha256"]:
        raise ValueError("Validation-selected checkpoint changed")
    data = json.loads((OUT / "dataset/valid/_annotations.coco.json").read_text())
    by_image = {}
    for row in data["annotations"]:
        x, y, w, h = row["bbox"]
        by_image.setdefault(row["image_id"], []).append([x, y, x + w, y + h])
    results = {}
    for arm in ["baseline", "trained"]:
        config = load_config(ROOT / "configs/player-high-detail-day-118575.json").detector
        config = replace(config, tiled_class_ids=[], threshold=0.15, class_thresholds={1: 0.15})
        if arm == "trained":
            config = replace(
                config,
                checkpoint_path=candidate["checkpoint"],
                expected_class_names=["football_player"],
                class_map={0: "player"},
                class_thresholds={0: 0.15},
            )
        detector = RFDETRDetector(config)
        thresholds = [0.35] if arm == "baseline" else record["thresholds"]
        counts = {str(t): {"TP": 0, "FP": 0, "FN": 0} for t in thresholds}
        for index, spec in enumerate(data["images"]):
            image = cv2.imread(str(OUT / "dataset/valid" / spec["file_name"]))
            rows = detector.detect(
                image, frame_index=spec["source_frame"], timestamp_seconds=spec["source_frame"] / 25
            )
            rows = class_aware_nms(rows, iou_threshold=0.4)
            truth = by_image.get(spec["id"], [])
            for threshold in thresholds:
                boxes = [
                    [v.bbox.x1, v.bbox.y1, v.bbox.x2, v.bbox.y2]
                    for v in rows
                    if v.confidence >= threshold
                ]
                iou = bbox_iou_matrix(truth, boxes)
                a, b = linear_sum_assignment(iou >= 0.5, maximize=True)
                matched = int((iou[a, b] >= 0.5).sum())
                values = counts[str(threshold)]
                values["TP"] += matched
                values["FP"] += len(boxes) - matched
                values["FN"] += len(truth) - matched
            if index % 50 == 0:
                print("VALIDATION CALIBRATION", arm, index, "/", len(data["images"]), flush=True)
        for threshold, values in counts.items():
            tp, fp, fn = values["TP"], values["FP"], values["FN"]
            values.update(
                precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn),
                F1=2 * tp / max(1, 2 * tp + fp + fn),
            )
        results[arm] = counts
        del detector
    baseline = results["baseline"]["0.35"]
    usable = [
        float(t)
        for t, v in results["trained"].items()
        if v["precision"] >= 0.95 * baseline["precision"]
        and v["recall"] >= 0.99 * baseline["recall"]
    ]
    chosen = (
        max(
            usable,
            key=lambda t: (
                results["trained"][str(t)]["F1"],
                results["trained"][str(t)]["precision"],
                t,
            ),
        )
        if usable
        else 0.35
    )
    write(
        OUT / "operating-point.json",
        {
            "selected_threshold": chosen,
            "calibration_guard_passed": bool(usable),
            "results": results,
            "candidate_sha256": candidate["sha256"],
            "plan_sha256": sha256_file(OUT / "operating-point-plan.json"),
            "fresh_match_used": False,
        },
    )
    print("OPERATING POINT", chosen, results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run"])
    {"prepare": prepare, "run": run}[parser.parse_args().stage]()
