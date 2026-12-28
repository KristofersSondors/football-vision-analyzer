"""Read-only validation diagnosis: native pixels, low-score predictions and scale tests.

Never writes annotations, training inputs or deployment settings. Oracle crops use
the known label location and must not be reported as automatic full-frame accuracy.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/diagnostics/partial-misses-20261026-v1"
BASE = ROOT / "outputs/training-experiments/partial-identity-approved-v1-comparison/baseline-0.50"
ADJ = ROOT / "outputs/training-experiments/partial-contact-100/chelsea-adjudicated-v1/_annotations.coco.json"
THRESHOLDS = (.02, .05, .15, .25, .35, .5, .74)


def crop_bounds(width, height, box, size):
    x, y, w, h = box
    size_x, size_y = min(size, width), min(size, height)
    left = max(0, min(width-size_x, round(x+w/2-size_x/2)))
    top = max(0, min(height-size_y, round(y+h/2-size_y/2)))
    return left, top, left+size_x, top+size_y


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax+aw, bx+bw)-max(ax, bx)) * max(0, min(ay+ah, by+bh)-max(ay, by))
    return intersection / (aw*ah+bw*bh-intersection) if intersection else 0.


def candidates(predictions, image_id, box):
    rows = [dict(p, iou=iou(box, p["bbox"])) for p in predictions if p["image_id"] == image_id]
    matches = sorted((p for p in rows if p["iou"] >= .5), key=lambda p: p["score"], reverse=True)
    closest = sorted(rows, key=lambda p: p["iou"], reverse=True)
    return {"matching_score": matches[0]["score"] if matches else None,
            "best_iou": closest[0] if closest else None}


def render(coco, adjudicated, image_dir, old_predictions):
    annotations = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    corrected = {a["image_id"]: a["bbox"] for a in adjudicated["annotations"]}
    panels, ledger = [], []
    (OUT / "visual").mkdir(exist_ok=True)
    for image in coco["images"]:
        if image.get("ball_visibility") != "visible_partial":
            continue
        idx = image["id"]
        frame = cv2.imread(str(image_dir / image["file_name"]))
        if frame is None:
            raise FileNotFoundError(image["file_name"])
        box = annotations[idx]
        hit = candidates(old_predictions, idx, box)["matching_score"]
        row = np.full((430, 1280, 3), 22, dtype=np.uint8)
        for column, (size, overlay) in enumerate(((320, True), (96, False), (96, True))):
            left, top, right, bottom = crop_bounds(image["width"], image["height"], box, size)
            view = frame[top:bottom, left:right].copy()
            if overlay:
                for bb, color in ((box, (255, 0, 255)), (corrected[idx], (255, 255, 0))):
                    x, y, w, h = bb
                    cv2.rectangle(view, (round(x-left), round(y-top)),
                                  (round(x+w-left), round(y+h-top)), color, 1)
            view = cv2.resize(view, (384, 384), interpolation=cv2.INTER_NEAREST)
            offset = column*424
            row[40:424, offset:offset+384] = view
        title = f"id {idx} | frame {image['source_frame_index']} | {'PASS' if hit else 'MISS'} | bbox {box[2]:.1f} x {box[3]:.1f}px"
        cv2.putText(row, title, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 1)
        cv2.imwrite(str(OUT / f"visual/id-{idx:03d}.png"), row)
        panels.append(row)
        ledger.append({"image_id": idx, "frame": image["source_frame_index"], "bbox": box,
                       "adjudicated_bbox": corrected[idx], "historical_pass_at_0_50": bool(hit),
                       "resized_box_at_896_square": [box[2]*896/image["width"], box[3]*896/image["height"]]})
    for offset in range(0, len(panels), 4):
        cv2.imwrite(str(OUT / f"visual/sheet-{offset//4+1:02d}.png"), np.vstack(panels[offset:offset+4]))
    _write_json_atomic(OUT / "cases.json", ledger)


def infer(coco, adjudicated, image_dir, provenance):
    from football_vision.detection.rfdetr import RFDETRDetector

    checkpoint = provenance["model"]["checkpoint_path"]
    base = replace(load_config(ROOT / "configs/ball-hf-full-1280-experimental.json").ball_detector,
                   checkpoint_path=checkpoint, threshold=.02, class_thresholds={0:.02},
                   nms_iou_threshold=.3, tiled_class_ids=[], tiled_fallback_threshold=None)
    summary = {}
    boxes = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    corrected = {a["image_id"]: a["bbox"] for a in adjudicated["annotations"]}
    selected = [i for i in coco["images"] if i.get("ball_visibility") == "visible_partial"]
    modes = (("full-896",896,False,None), ("tiles-896",896,True,None),
             ("oracle-crop-320",896,False,320), ("oracle-crop-640",896,False,640),
             ("full-1280",1280,False,None))
    for name, resolution, tiled, crop in modes:
        target = OUT / name
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        config = replace(base, inference_resolution=resolution, tiled_class_ids=[0] if tiled else [])
        detector = RFDETRDetector(config)
        predictions = []
        started = time.monotonic()
        images = selected if crop else coco["images"]
        for position, image in enumerate(images, 1):
            frame = cv2.imread(str(image_dir/image["file_name"]))
            if frame is None:
                raise FileNotFoundError(image["file_name"])
            left, top = 0, 0
            if crop:
                left, top, right, bottom = crop_bounds(image["width"], image["height"], boxes[image["id"]], crop)
                frame = frame[top:bottom, left:right]
            detections = class_aware_nms(detector.detect(frame, frame_index=image["source_frame_index"],
                timestamp_seconds=image.get("source_timestamp_seconds",0.)), iou_threshold=.3)
            for d in detections:
                predictions.append({"image_id": image["id"], "category_id":1,
                                    "bbox":[d.bbox.x1+left,d.bbox.y1+top,d.bbox.width,d.bbox.height],
                                    "score":d.confidence})
            if position % 25 == 0 or position == len(images):
                print(f"{name}: {position}/{len(images)}", flush=True)
        target.mkdir()
        _write_json_atomic(target / "predictions.coco.json", predictions)
        per_case = [{"image_id": i["id"], "original":candidates(predictions,i["id"],boxes[i["id"]]),
                     "adjudicated":candidates(predictions,i["id"],corrected[i["id"]])} for i in selected]
        result = {"checkpoint_sha256":provenance["model"]["checkpoint_sha256"],
                  "view":name, "known_target_location_used":bool(crop), "inference_floor":.02,
                  "elapsed_inference_seconds":time.monotonic()-started, "cases":per_case}
        if not crop:
            result["original_metrics"] = evaluate_ball_predictions(coco,predictions,thresholds=THRESHOLDS)
            result["adjudicated_metrics"] = evaluate_ball_predictions(adjudicated,predictions,thresholds=THRESHOLDS)
        _write_json_atomic(target / "diagnosis.json",result)
        summary[name] = result
        _write_json_atomic(OUT / "inference-summary.json",summary)
        del detector
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only",action="store_true")
    args = parser.parse_args()
    report_path = BASE / "report.json"
    report = json.loads(report_path.read_text())
    path = Path(report["annotation_file"])
    protected = {str(path): report["annotation_sha256"],
                 report["model"]["checkpoint_path"]:report["model"]["checkpoint_sha256"],
                 str(ADJ):sha256_file(ADJ), str(report_path):sha256_file(report_path)}
    for file, digest in protected.items():
        if sha256_file(Path(file)) != digest:
            raise ValueError(f"Input changed: {file}")
    coco = json.loads(path.read_text())
    adjudicated = json.loads(ADJ.read_text())
    if coco["images"] != adjudicated["images"]:
        raise ValueError("Adjudicated image set differs")
    OUT.mkdir(parents=True,exist_ok=True)
    _write_json_atomic(OUT/"provenance.json", {"protected_inputs":protected,"training_admitted":False,
        "deployment_changed":False,"test_opened":False,"oracle_crops_are_not_automatic_detection":True})
    render(coco,adjudicated,path.parent,json.loads(Path(report["prediction_file"]).read_text()))
    if not args.render_only:
        infer(coco,adjudicated,path.parent,report)
    for file, digest in protected.items():
        if sha256_file(Path(file)) != digest:
            raise ValueError(f"Input changed during inspection: {file}")
    print("Inspection outputs saved; source labels and checkpoint unchanged",flush=True)


if __name__ == "__main__":
    main()
