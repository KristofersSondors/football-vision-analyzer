"""Fresh-source screening of the FROZEN recovery policy; publisher labels provisional.

No fitting or threshold selection, no temporal evidence with unknown extraction
timing, no training admission, and no production-default modification.
"""

import gc
import json
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from evaluate_ball_detector import _evaluation_detector_config
from probe_goal_agreement import load
from stage_soccersum_evaluation import DEST, OUT, ROOT
from validate_goal_continuous import BASE, FOCUSED, OLDER

from football_vision.calibration import DynamicPitchRegionFilter, PitchColorProfile
from football_vision.common.config import FieldFilterConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import create_detector
from football_vision.detection.confirmed_recovery import confirmed_ball_recovery
from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

DATA = DEST / "coco/valid"


def inference(coco, name, checkpoint, resolution, tiled):
    output = OUT / f"{name}.predictions.json"
    manifest = OUT / f"{name}.manifest.json"
    config, _ = _evaluation_detector_config(
        ROOT
        / (
            "configs/ball-resolution-probe-tiled-896.json"
            if tiled
            else "configs/ball-hf-full-1280-experimental.json"
        ),
        checkpoint_override=checkpoint,
        resolution=resolution,
        inference_floor=0.05,
    )
    expected = {
        "checkpoint_sha256": sha256_file(checkpoint),
        "annotations_sha256": sha256_file(DATA / "_annotations.coco.json"),
        "config": repr(config),
    }
    if output.exists():
        saved = json.loads(manifest.read_text())
        if saved["inputs"] != expected or saved["predictions_sha256"] != sha256_file(output):
            raise ValueError("Cache inputs or content changed")
        print(f"Verified cached {name}", flush=True)
        return
    detector = create_detector(config)
    predictions = []
    started = time.monotonic()
    try:
        for index, im in enumerate(coco["images"]):
            path = DATA / im["file_name"]
            if sha256_file(path) != im["image_sha256"]:
                raise ValueError("Source image changed")
            frame = cv2.imread(str(path))
            for d in detector.detect(frame, frame_index=im["id"], timestamp_seconds=0):
                b = d.bbox
                predictions.append(
                    {
                        "image_id": im["id"],
                        "category_id": 1,
                        "score": d.confidence,
                        "bbox": [b.x1, b.y1, b.width, b.height],
                    }
                )
            if index % 50 == 0:
                progress = {
                    "stage": name,
                    "images": index + 1,
                    "total": len(coco["images"]),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                }
                _write_json_atomic(OUT / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        _write_json_atomic(output, predictions)
        _write_json_atomic(
            manifest,
            {
                "inputs": expected,
                "predictions_sha256": sha256_file(output),
                "elapsed_seconds": time.monotonic() - started,
            },
        )
    finally:
        del detector
        gc.collect()
        torch.cuda.empty_cache()


def recover(coco):
    primary, zoom, full, independent = [
        load(OUT / f"{name}.predictions.json")
        for name in ["primary", "zoom", "full", "independent"]
    ]
    groups = defaultdict(list)
    for im in coco["images"]:
        groups[im["source_sequence"]].append(im)
    selected = []
    for number, (group, images) in enumerate(groups.items(), 1):
        histogram = np.zeros(180)
        for im in images[:: max(1, len(images) // 12)]:
            px = cv2.imread(str(DATA / im["file_name"]))
            hsv = cv2.cvtColor(cv2.resize(px, (480, 270)), cv2.COLOR_BGR2HSV)
            mask = (
                (hsv[:, :, 0] >= 25)
                & (hsv[:, :, 0] <= 95)
                & (hsv[:, :, 1] >= 35)
                & (hsv[:, :, 2] >= 25)
            )
            counts = np.bincount(hsv[:, :, 0][mask], minlength=180).astype(float)
            if counts.sum():
                histogram += counts / counts.sum()
        center = int(np.argmax(np.convolve(histogram, np.ones(9) / 9, mode="same")))
        profile = PitchColorProfile(
            center, max(0, center - 10), min(179, center + 10), 45, 50, 12, 12, 0
        )
        im = images[0]
        field = DynamicPitchRegionFilter(
            FieldFilterConfig(
                enabled=True,
                strategy="automatic",
                include_uncertain=True,
                hold_last_seconds=0,
                near_touchline_ball_gate_enabled=True,
            ),
            profile,
            width=im["width"],
            height=im["height"],
            fps=25,
        )
        allowed = {}
        for im in images:
            iid = im["id"]
            allowed[iid * 2] = set()
            if any(p["score"] >= 0.5 for p in primary[iid]):
                continue
            choices = [p for p in zoom[iid] if p["score"] >= 0.6]
            if not choices:
                continue
            ds = []
            for idx, p in enumerate(choices):
                x, y, w, h = p["bbox"]
                ds.append(
                    Detection(str(idx), iid, 0, "ball", p["score"], BoundingBox(x, y, x + w, y + h))
                )
            field.reset()
            good, _ = field.partition(ds, frame=cv2.imread(str(DATA / im["file_name"])))
            allowed[iid * 2] = {tuple(choices[int(d.detection_id)]["bbox"]) for d in good}
        # Artificially separated keys deliberately DISABLE adjacent-frame recovery.
        # Do not pretend ordered stills are consecutive decoded video frames.
        streams = [
            {im["id"] * 2: data[im["id"]] for im in images}
            for data in [primary, zoom, full, independent]
        ]
        selected.extend(
            confirmed_ball_recovery(
                *streams, allowed, frame_indices=sorted(im["id"] * 2 for im in images)
            )
        )
        print(f"Pitch/confirmation group {number}/{len(groups)}: {group}", flush=True)
    return [p for ps in primary.values() for p in ps if p["score"] >= 0.5], selected


def main():
    coco = json.loads((DATA / "_annotations.coco.json").read_text())
    for args in [
        ("primary", BASE, 896, False),
        ("zoom", FOCUSED, 896, True),
        ("full", FOCUSED, 1280, False),
        ("independent", OLDER, 896, False),
    ]:
        inference(coco, *args)
    if "--report-only" in sys.argv:
        primary = [
            p
            for p in json.loads((OUT / "primary.predictions.json").read_text())
            if p["score"] >= 0.5
        ]
        candidate = json.loads((OUT / "candidate.predictions.json").read_text())
    else:
        primary, candidate = recover(coco)
        _write_json_atomic(OUT / "candidate.predictions.json", candidate)
    objects = json.loads((DEST / "all-objects.json").read_text())
    names = {4: "logo", 5: "penalty_mark", 6: "corner_flag", 7: "goal_net"}
    confusers = [
        dict(p, kind=names[p["source_class_id"]]) for p in objects if p["source_class_id"] in names
    ]
    report = {
        "provisional_publisher_labels": True,
        "production_changed": False,
        "training_changed": False,
        "temporal_recovery_disabled": True,
        "reason": "Source extraction timing unverified",
        "results": {},
    }
    for name, predictions in [("baseline", primary), ("candidate", candidate)]:
        report["results"][name] = {
            "metrics": summarize_published_box_matches(coco, predictions),
            "confusers": audit_ball_confusers(coco, predictions, confusers),
        }
    _write_json_atomic(OUT / "provisional-report.json", report)
    _write_json_atomic(OUT / "progress.json", {"stage": "completed", "review_required": True})
    for name, row in report["results"].items():
        print(
            name,
            json.dumps(
                {
                    key: row["metrics"][key]
                    for key in [
                        "publisher_box_matches",
                        "unmatched_predictions",
                        "unmatched_publisher_boxes",
                        "published_box_recall",
                    ]
                }
            ),
            row["confusers"]["false_object_overlap_counts"],
        )


if __name__ == "__main__":
    main()
