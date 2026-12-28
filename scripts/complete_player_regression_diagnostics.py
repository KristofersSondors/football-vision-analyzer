"""Complete the audit while separately reproducing legacy FP16 score semantics."""

import argparse
import importlib.metadata
import json
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from diagnose_focused_player_regression import OUT as FIRST
from diagnose_focused_player_regression import plan as first_plan
from expanded_player_detector import ROOT, write
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT as PRIOR
from prepare_hard_player_detector import detector_config

from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.threshold_safe_rfdetr import ThresholdSafeRFDETRDetector
from football_vision.evaluation.player_detection_diagnostics import (
    complete_detection_counts,
    player_detection_counts,
    select_validation_candidate,
)
from football_vision.pipeline import sha256_file

OUT = FIRST.with_name(FIRST.name.removesuffix("v1") + "v2")


def prepare():
    original = first_plan()
    probe = FIRST / "reproduction-probe-v1/report.json"
    if not probe.exists():
        raise ValueError("Investigate the original reproduction failure first")
    OUT.mkdir(exist_ok=False)
    source_hashes = {}
    for path in [
        Path(__file__),
        ROOT / "src/football_vision/detection/threshold_safe_rfdetr.py",
        ROOT / "src/football_vision/evaluation/player_detection_diagnostics.py",
    ]:
        relative = path.relative_to(ROOT)
        target = OUT / "source-snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        source_hashes[relative.as_posix()] = sha256_file(path)
    partial = json.loads((FIRST / "partial-results.json").read_text())
    receipt_hashes = {f"{r['model']}-r{r['resolution']}.jsonl": r["raw_sha256"] for r in partial}
    probe_value = json.loads(probe.read_text())
    receipt_hashes["epoch-03-r896.jsonl"] = probe_value["cache_sha256"]
    cached = []
    for name, expected in receipt_hashes.items():
        path = FIRST / "raw" / name
        if sha256_file(path) != expected:
            raise ValueError("Previously captured validation measurements changed")
        cached.append({"path": str(path), "name": name, "sha256": expected})
    write(
        OUT / "locked-plan.json",
        {
            "source_sha256": source_hashes,
            "parent_plan_sha256": sha256_file(FIRST / "locked-plan.json"),
            "reproduction_probe_sha256": sha256_file(probe),
            "models": original["models"],
            "packages": original["packages"],
            "cached_inputs": cached,
            "resolutions": original["resolutions"],
            "thresholds": original["thresholds"][1:],
            "nms_iou": original["nms_iou"],
            "selection": original["selection"],
            "semantics": "Capture at .05, score at >=.1 in float-valued inclusive semantics. Cached legacy captures omit only their .05 quantization bin, below every scored threshold. New captures use an opt-in one-bin retrieval-floor guard with unchanged final class cutoffs and source scores. Independently reapply scores.float16 > threshold.float16 before NMS to reproduce every original 896 crop control, including epoch3's one missing boundary-bin observation. Legacy results remain immutable. No new fit, test-video selection, tracker relaxation, score boosting or default promotion.",
        },
    )


def plan():
    first_plan()
    p = json.loads((OUT / "locked-plan.json").read_text())
    if (
        sha256_file(FIRST / "locked-plan.json") != p["parent_plan_sha256"]
        or sha256_file(FIRST / "reproduction-probe-v1/report.json")
        != p["reproduction_probe_sha256"]
    ):
        raise ValueError("Prior diagnosis evidence changed")
    for relative, expected in p["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Corrected audit implementation changed after lock")
    if p["packages"] != {name: importlib.metadata.version(name) for name in p["packages"]}:
        raise ValueError("Diagnostic library versions changed")
    return p


def scan():
    p = plan()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise ValueError("Local inference GPU unavailable")
    folder = OUT / "raw"
    folder.mkdir(exist_ok=False)
    cached = {r["name"]: r for r in p["cached_inputs"]}
    data = json.loads((PRIOR / "dataset/valid/_annotations.coco.json").read_text())
    ledger = {
        r["path"]: r["sha256"] for r in json.loads((PRIOR / "dataset-ledger.json").read_text())
    }
    for image in data["images"]:
        path = PRIOR / "dataset/valid" / image["file_name"]
        if sha256_file(path) != ledger[str(path.relative_to(PRIOR))]:
            raise ValueError("Validation pixels changed")
    annotations = defaultdict(list)
    for row in data["annotations"]:
        x, y, w, h = row["bbox"]
        annotations[row["image_id"]].append([x, y, x + w, y + h])
    references = json.loads((PRIOR / "crop-selection.json").read_text())["results"]
    results, controls, receipts = [], [], []
    started = time.perf_counter()
    for model in p["models"]:
        if sha256_file(Path(model["checkpoint"])) != model["sha256"]:
            raise ValueError("Frozen checkpoint changed")
        for resolution in p["resolutions"]:
            path = folder / f"{model['name']}-r{resolution}.jsonl"
            reused = path.name in cached
            if reused:
                source = cached[path.name]
                if sha256_file(Path(source["path"])) != source["sha256"]:
                    raise ValueError("Frozen diagnostic cache changed")
                shutil.copy2(source["path"], path)
            else:
                detector = ThresholdSafeRFDETRDetector(
                    replace(
                        detector_config(checked()),
                        checkpoint_path=model["checkpoint"],
                        inference_resolution=resolution,
                        threshold=0.05,
                        class_thresholds={0: 0.05},
                    )
                )
                with path.open("x", encoding="utf-8") as stream:
                    for index, image in enumerate(data["images"]):
                        pixels = cv2.imread(str(PRIOR / "dataset/valid" / image["file_name"]))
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
                        if index % 50 == 0:
                            write(
                                OUT / "status.json",
                                {
                                    "status": "validation_diagnostics",
                                    "model": model["name"],
                                    "resolution": resolution,
                                    "images": index + 1,
                                    "total": len(data["images"]),
                                    "default_changed": False,
                                },
                                exclusive=False,
                            )
                del detector
                torch.cuda.empty_cache()
            measurements = [json.loads(line) for line in path.read_text().splitlines()]
            if [(r["image_id"], r["file_name"]) for r in measurements] != [
                (r["id"], r["file_name"]) for r in data["images"]
            ]:
                raise ValueError("Validation measurement coverage or order differs")
            counters = {(nms, t): Counter() for nms in p["nms_iou"] for t in p["thresholds"]}
            ref = references["initial" if model["epoch"] == 0 else str(model["epoch"])][
                "thresholds"
            ]
            legacy = {float(t): Counter() for t in ref} if resolution == 896 else {}
            for image, measurement in zip(data["images"], measurements, strict=True):
                rows = [Detection.from_dict(r) for r in measurement["detections"]]
                if any(float(np.float16(r.confidence)) != r.confidence for r in rows):
                    raise ValueError(
                        "Cannot claim legacy half-precision reproduction on non-half scores"
                    )

                def count(values, threshold):
                    return player_detection_counts(
                        annotations[image["id"]],
                        [
                            [r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2, r.confidence]
                            for r in values
                        ],
                        threshold=threshold,
                        width=image["width"],
                        height=image["height"],
                    )

                for nms in p["nms_iou"]:
                    kept = class_aware_nms(rows, iou_threshold=nms)
                    for threshold in p["thresholds"]:
                        counters[nms, threshold].update(count(kept, threshold))
                for threshold in legacy:
                    accepted = [r for r in rows if np.float16(r.confidence) > np.float16(threshold)]
                    legacy[threshold].update(
                        count(class_aware_nms(accepted, iou_threshold=0.4), threshold)
                    )
            for threshold, counts in legacy.items():
                actual, expected = complete_detection_counts(counts), ref[str(threshold)]
                if any(actual[key] != expected[key] for key in expected):
                    raise ValueError(f"Legacy control still differs: {model['name']} {threshold}")
                controls.append(
                    {
                        "model": model["name"],
                        "threshold": threshold,
                        "counts": actual,
                        "reproduced_exactly": True,
                    }
                )
            for (nms, threshold), counts in counters.items():
                results.append(
                    {
                        "model": model["name"],
                        "epoch": model["epoch"],
                        "checkpoint": model["checkpoint"],
                        "checkpoint_sha256": model["sha256"],
                        "resolution": resolution,
                        "nms_iou": nms,
                        "threshold": threshold,
                        "counts": complete_detection_counts(counts),
                    }
                )
            receipts.append(
                {
                    "name": path.name,
                    "sha256": sha256_file(path),
                    "images": len(measurements),
                    "reused": reused,
                }
            )
            print(
                "CORRECTED DIAGNOSTIC",
                model["name"],
                resolution,
                "controls",
                len(controls),
                flush=True,
            )
    baseline = next(
        r["counts"]
        for r in results
        if r["epoch"] == 0
        and r["resolution"] == 896
        and r["nms_iou"] == 0.4
        and r["threshold"] == 0.35
    )
    candidate = select_validation_candidate(
        results,
        baseline,
        minimum_gain=p["selection"]["minimum_absolute_recall_gain"],
        precision_slack=p["selection"]["precision_slack"],
    )
    summaries = []
    for model in p["models"]:
        for resolution in p["resolutions"]:
            feasible = [
                r
                for r in results
                if r["model"] == model["name"]
                and r["resolution"] == resolution
                and r["counts"]["precision"] >= baseline["precision"] - 0.005
            ]
            summaries.append(
                {
                    "model": model["name"],
                    "resolution": resolution,
                    "best_precision_guarded_diagnostic": max(
                        feasible, key=lambda r: (r["counts"]["TP"], r["counts"]["precision"])
                    )
                    if feasible
                    else None,
                }
            )
    write(
        OUT / "diagnostics.json",
        {
            "baseline": baseline,
            "candidate": candidate,
            "results": results,
            "legacy_control_reproductions": controls,
            "raw_receipts": receipts,
            "precision_guarded_summaries": summaries,
            "elapsed_seconds": time.perf_counter() - started,
            "default_changed": False,
            "selection_uses_only_validation_crops": True,
            "sealed_reserves_opened": False,
        },
    )
    write(
        OUT / "status.json",
        {"status": "completed", "candidate_found": candidate is not None, "default_changed": False},
        exclusive=False,
    )
    print("CANDIDATE", json.dumps(candidate), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "scan"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "scan": scan}[args.stage]()
    except Exception as error:
        if OUT.exists():
            write(
                OUT / "status.json",
                {"status": "failed", "error": repr(error), "default_changed": False},
                exclusive=False,
            )
        raise
