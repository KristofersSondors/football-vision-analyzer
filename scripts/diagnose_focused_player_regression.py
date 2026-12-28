"""Frozen validation-only confidence/detail/NMS audit of the rejected player fit."""

import argparse
import importlib.metadata
import json
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from expanded_player_detector import ROOT, write
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT as PRIOR
from prepare_hard_player_detector import detector_config

from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_detection_diagnostics import (
    complete_detection_counts,
    player_detection_counts,
    select_validation_candidate,
)
from football_vision.pipeline import sha256_file

OUT = PRIOR.parent / "player-regression-diagnosis-20261113-v1"
PACKAGES = ["rfdetr", "torch", "torchvision", "numpy", "opencv-python"]


def prepare():
    p = checked()
    fitted = json.loads((PRIOR / "fit-completed.json").read_text())
    models = [{"name": "initial", "epoch": 0, **p["initial"]}]
    models.extend({"name": f"epoch-{r['epoch']:02d}", **r} for r in fitted["epochs"])
    for model in models:
        if sha256_file(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError("Prior weights changed")
    OUT.mkdir(exist_ok=False)
    sources = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/evaluation/player_detection_diagnostics.py",
        ROOT / "src/football_vision/detection/rfdetr.py",
        ROOT / "src/football_vision/detection/postprocess.py",
    ]:
        relative = path.relative_to(ROOT)
        destination = OUT / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        sources[relative.as_posix()] = sha256_file(path)
    write(
        OUT / "locked-plan.json",
        {
            "source_sha256": sources,
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
            "prior_fit_plan_sha256": sha256_file(PRIOR / "fit-plan.json"),
            "prior_crop_selection_sha256": sha256_file(PRIOR / "crop-selection.json"),
            "prior_dataset_ledger_sha256": sha256_file(PRIOR / "dataset-ledger.json"),
            "validation_annotations_sha256": sha256_file(
                PRIOR / "dataset/valid/_annotations.coco.json"
            ),
            "models": models,
            "resolutions": [896, 1024, 1280],
            "thresholds": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.55, 0.65],
            "nms_iou": [0.4, 0.6],
            "selection": {
                "minimum_confidence": 0.35,
                "precision_slack": 0.005,
                "minimum_absolute_recall_gain": 0.02,
                "tiny_and_overlap_matches_nondecreasing": True,
                "tie_order": "max TP, precision, lower resolution, earlier epoch, lower NMS IoU, higher confidence",
            },
            "limits": "Exploratory validation-only diagnostics over 150 crops/50 moments. Not independent generalization evidence. No new training, no label or split changes, no full-video metrics for selection, no scores rewritten, no tracker birth/high thresholds lowered, no defaults promoted. All final/new-time reserves remain sealed. Low confidence points are diagnostic only. Same 896/.35/.4 counts must reproduce the previous crop selection exactly before considering other operating points.",
        },
    )


def plan():
    checked()
    p = json.loads((OUT / "locked-plan.json").read_text())
    for relative, expected in p["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Diagnostic implementation changed after lock")
    for relative, key in [
        ("fit-plan.json", "prior_fit_plan_sha256"),
        ("crop-selection.json", "prior_crop_selection_sha256"),
        ("dataset-ledger.json", "prior_dataset_ledger_sha256"),
        ("dataset/valid/_annotations.coco.json", "validation_annotations_sha256"),
    ]:
        if sha256_file(PRIOR / relative) != p[key]:
            raise ValueError("Original experiment inputs changed")
    if p["packages"] != {name: importlib.metadata.version(name) for name in PACKAGES}:
        raise ValueError("Installed diagnostic dependencies changed")
    return p


def scan():
    p = plan()
    if not torch.cuda.is_available():
        raise ValueError("Local GPU unavailable; not silently starting a long CPU run")
    torch.set_num_threads(4)
    data = json.loads((PRIOR / "dataset/valid/_annotations.coco.json").read_text())
    ledger = {
        r["path"]: r["sha256"] for r in json.loads((PRIOR / "dataset-ledger.json").read_text())
    }
    for image in data["images"]:
        path = PRIOR / "dataset/valid" / image["file_name"]
        if sha256_file(path) != ledger[str(path.relative_to(PRIOR))]:
            raise ValueError("Validation pixels changed")
    reference = json.loads((PRIOR / "crop-selection.json").read_text())["results"]
    annotations = defaultdict(list)
    for row in data["annotations"]:
        x, y, w, h = row["bbox"]
        annotations[row["image_id"]].append([x, y, x + w, y + h])
    raw = OUT / "raw"
    raw.mkdir(exist_ok=False)
    results, started = [], time.perf_counter()
    for model in p["models"]:
        if sha256_file(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError("Diagnostic model changed")
        for resolution in p["resolutions"]:
            path = raw / f"{model['name']}-r{resolution}.jsonl"
            config = replace(
                detector_config(checked()),
                checkpoint_path=model["checkpoint"],
                inference_resolution=resolution,
                threshold=0.05,
                class_thresholds={0: 0.05},
            )
            detector = RFDETRDetector(config)
            counters = {
                (nms, threshold): Counter() for nms in p["nms_iou"] for threshold in p["thresholds"]
            }
            with path.open("x", encoding="utf-8") as stream:
                for index, image in enumerate(data["images"]):
                    pixels = cv2.imread(str(PRIOR / "dataset/valid" / image["file_name"]))
                    if pixels is None:
                        raise ValueError("Validation image cannot be decoded")
                    rows = detector.detect(
                        pixels,
                        frame_index=image["source_frame"],
                        timestamp_seconds=image["source_frame"] / 25,
                    )
                    stream.write(
                        json.dumps(
                            {
                                "image_id": image["id"],
                                "file_name": image["file_name"],
                                "detections": [r.to_dict() for r in rows],
                            }
                        )
                        + "\n"
                    )
                    for nms in p["nms_iou"]:
                        kept = class_aware_nms(rows, iou_threshold=nms)
                        measured = [
                            [r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2, r.confidence] for r in kept
                        ]
                        for threshold in p["thresholds"]:
                            counters[nms, threshold].update(
                                player_detection_counts(
                                    annotations[image["id"]],
                                    measured,
                                    threshold=threshold,
                                    width=image["width"],
                                    height=image["height"],
                                )
                            )
                    if index % 50 == 0:
                        write(
                            OUT / "status.json",
                            {
                                "status": "validation_diagnostics",
                                "model": model["name"],
                                "resolution": resolution,
                                "images": index + 1,
                                "total": len(data["images"]),
                                "elapsed_seconds": time.perf_counter() - started,
                                "default_changed": False,
                            },
                            exclusive=False,
                        )
            finished = {key: complete_detection_counts(value) for key, value in counters.items()}
            if resolution == 896:
                previous = reference["initial" if model["epoch"] == 0 else str(model["epoch"])][
                    "thresholds"
                ]
                for threshold, expected in previous.items():
                    actual = finished[0.4, float(threshold)]
                    if any(actual[key] != expected[key] for key in expected):
                        raise ValueError(
                            f"Old crop control failed to reproduce: {model['name']} {threshold}"
                        )
            for (nms, threshold), counts in finished.items():
                results.append(
                    {
                        "model": model["name"],
                        "epoch": model["epoch"],
                        "checkpoint": model["checkpoint"],
                        "checkpoint_sha256": model["sha256"],
                        "resolution": resolution,
                        "threshold": threshold,
                        "nms_iou": nms,
                        "counts": counts,
                        "raw_sha256": sha256_file(path),
                    }
                )
            write(OUT / "partial-results.json", results, exclusive=False)
            print(
                "VALIDATION DIAGNOSTIC",
                model["name"],
                resolution,
                json.dumps(finished[0.4, 0.35]),
                flush=True,
            )
            del detector
            torch.cuda.empty_cache()
    write(
        OUT / "scan-completed.json",
        {
            "results": results,
            "elapsed_seconds": time.perf_counter() - started,
            "all_original_operating_points_reproduced": True,
        },
    )
    report()


def report():
    p = plan()
    scanned = json.loads((OUT / "scan-completed.json").read_text())
    rows = scanned["results"]
    baseline = next(
        r["counts"]
        for r in rows
        if r["epoch"] == 0
        and r["resolution"] == 896
        and r["nms_iou"] == 0.4
        and r["threshold"] == 0.35
    )
    candidate = select_validation_candidate(
        rows,
        baseline,
        minimum_gain=p["selection"]["minimum_absolute_recall_gain"],
        precision_slack=p["selection"]["precision_slack"],
    )
    summaries = []
    for model in p["models"]:
        for resolution in p["resolutions"]:
            options = [
                r
                for r in rows
                if r["model"] == model["name"]
                and r["resolution"] == resolution
                and r["nms_iou"] == 0.4
                and r["counts"]["precision"] >= baseline["precision"] - 0.005
            ]
            summaries.append(
                {
                    "model": model["name"],
                    "resolution": resolution,
                    "best_precision_guarded_diagnostic": max(
                        options, key=lambda r: (r["counts"]["TP"], r["counts"]["precision"])
                    )
                    if options
                    else None,
                }
            )
    write(
        OUT / "diagnostics.json",
        {
            "baseline": baseline,
            "candidate": candidate,
            "precision_guarded_summaries": summaries,
            "results": rows,
            "all_original_operating_points_reproduced": scanned[
                "all_original_operating_points_reproduced"
            ],
            "elapsed_seconds": scanned["elapsed_seconds"],
            "default_changed": False,
            "sealed_reserves_opened": False,
            "selection_uses_only_validation_crops": True,
        },
    )
    write(
        OUT / "status.json",
        {
            "status": "validation_diagnostics_completed",
            "candidate_found": candidate is not None,
            "default_changed": False,
        },
        exclusive=False,
    )
    print("VALIDATION CANDIDATE", json.dumps(candidate), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "scan", "report"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "scan": scan, "report": report}[args.stage]()
    except Exception as error:
        if OUT.exists():
            write(
                OUT / "status.json",
                {"status": "failed", "error": repr(error), "default_changed": False},
                exclusive=False,
            )
        raise
