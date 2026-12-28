"""Reproduce selected candidates in their original tiled inference windows."""
import argparse
import json
import re
from dataclasses import replace
from pathlib import Path

import cv2
from compare_ball_preprocessing import transform

from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.detection.rfdetr import _tile_bounds
from football_vision.training.integrity import sha256_file


def overlap(a,b):
    intersection = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.0


def run(args):
    manifest_path = args.sequences/"manifest.json"
    review_path = args.sequences/"candidate-review.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    job = Path(manifest["source_job"])
    source_manifest = json.loads((job/"manifest.json").read_text(encoding="utf-8"))
    source = Path(source_manifest["source_video"])
    if (sha256_file(source) != manifest["source_sha256"]
        or sha256_file(job/"detections.jsonl") != review["source_records_sha256"]):
        raise ValueError("Reviewed source provenance mismatch")
    config = load_config(args.config).ball_detector
    if config is None or sha256_file(Path(config.checkpoint_path)) != source_manifest["checkpoint_sha256"]:
        raise ValueError("Original ball checkpoint required")
    original = source_manifest["configuration"]["ball_detector"]
    if (config.tile_rows,config.tile_columns,config.tile_overlap_ratio) != (original["tile_rows"],original["tile_columns"],original["tile_overlap_ratio"]):
        raise ValueError("Tile settings changed")
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise ValueError("Candidate checkpoint is missing")
        config = replace(config,checkpoint_path=str(args.checkpoint.resolve()))
    detector = create_detector(replace(config,tiled_class_ids=()))
    decisions = {d["frame"]:d for d in review["decisions"] if d["identity"] != "uncertain"}
    args.output.mkdir(parents=True,exist_ok=False)
    report = {"source_sha256":manifest["source_sha256"],"review_sha256":sha256_file(review_path),
              "checkpoint_sha256":sha256_file(Path(config.checkpoint_path)),
              "config_sha256":sha256_file(args.config),"script_sha256":sha256_file(Path(__file__)),
              "checkpoint_override":str(args.checkpoint.resolve()) if args.checkpoint else None,
              "comparison":"Candidate-location IoU >= 0.3 against original proposal; not exact ball-ground-truth accuracy",
              "training_labels_created":False,"results":[],"skipped":[]}
    cap = cv2.VideoCapture(str(source))
    try:
        for sequence in manifest["sequences"]:
            candidate = sequence["candidate"]
            index = candidate["frame_index"]
            if index not in decisions:
                continue
            match = re.search(r"-tile(\d+)-",candidate["detection_id"])
            if not match:
                report["skipped"].append({"frame":index,"reason":"Recovery crop, not original tiled inference"})
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,pixels = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index+1:
                raise ValueError("Exact frame decoding failed")
            x,y,right,bottom = _tile_bounds(frame_width=pixels.shape[1],frame_height=pixels.shape[0],
                  rows=config.tile_rows,columns=config.tile_columns,overlap_ratio=config.tile_overlap_ratio)[int(match[1])]
            crop = pixels[y:bottom,x:right]
            cv2.imwrite(str(args.output/f"frame-{index}-original-window.png"),crop)
            bbox = candidate["bbox"]
            target = [bbox["x1"]-x,bbox["y1"]-y,bbox["x2"]-x,bbox["y2"]-y]
            result = {"frame":index,"identity":decisions[index]["identity"],"original_score":candidate["confidence"],
                      "tile_xyxy":[x,y,right,bottom],"scores":{}}
            for mode in ("raw","gamma","clahe"):
                detections = detector.detect(transform(crop,mode),frame_index=index,timestamp_seconds=candidate["timestamp_seconds"])
                matched = [d.confidence for d in detections if overlap(target,[d.bbox.x1,d.bbox.y1,d.bbox.x2,d.bbox.y2]) >= .3]
                result["scores"][mode] = max(matched,default=None)
            report["results"].append(result)
            print(json.dumps(result),flush=True)
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed",error=str(exc))
        raise
    finally:
        cap.release()
        with (args.output/"comparison.json").open("x",encoding="utf-8") as handle:
            json.dump(report,handle,indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequences",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,help="Explicit candidate weights; no automatic model promotion")
    run(p.parse_args())
