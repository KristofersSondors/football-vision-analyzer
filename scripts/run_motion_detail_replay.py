"""Causal two-scale ROI replay, matched decoded-video baseline, no training/export."""
import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.motion_detail import MotionDetailPolicy, MotionDetailRecovery
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.tracking import BallTracker
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/experiments/motion-detail-replay-v1"
VIDEO = ROOT/"data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
ANN = ROOT/"data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json"
CHECKPOINT = ROOT/"models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth"


def rows(detector,frame,index,timestamp,left=0,top=0):
    result = []
    for d in class_aware_nms(detector.detect(frame,frame_index=index,timestamp_seconds=timestamp),iou_threshold=.3):
        b = d.bbox
        result.append({"image_id":index,"category_id":1,"score":d.confidence,
                       "bbox":[b.x1+left,b.y1+top,b.width,b.height]})
    return result


def track_rows(tracker,observations,index,timestamp):
    ds = [Detection(f"{index}-{j}",index,timestamp,"ball",p["score"],
                    BoundingBox(p["bbox"][0],p["bbox"][1],p["bbox"][0]+p["bbox"][2],p["bbox"][1]+p["bbox"][3]),role="ball")
          for j,p in enumerate(observations)]
    return [{"image_id":index,"category_id":1,"score":d.confidence,
             "bbox":[d.bbox.x1,d.bbox.y1,d.bbox.width,d.bbox.height]} for d in tracker.update(ds,timestamp_seconds=timestamp)]


def main():
    global OUT,VIDEO,ANN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,default=VIDEO)
    parser.add_argument("--annotations",type=Path,default=ANN)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    args = parser.parse_args()
    OUT,VIDEO,ANN = args.output_dir.resolve(),args.video.resolve(),args.annotations.resolve()
    OUT.mkdir(parents=True,exist_ok=False)
    policy = MotionDetailPolicy()
    configuration = load_config(ROOT/"configs/ball-hf-full-1280-experimental.json")
    coco = json.loads(ANN.read_text())
    if sha256_file(VIDEO) != coco["info"]["source_sha256"]:
        raise ValueError("Source video does not match reviewed annotation provenance")
    protected = {str(p):sha256_file(p) for p in (VIDEO,ANN,CHECKPOINT,
        ROOT/"src/football_vision/detection/motion_detail.py")}
    _write_json_atomic(OUT/"frozen-policy.json",{
        "policy":asdict(policy),"protected_inputs":protected,"training_started":False,
        "production_changed":False,"test_opened":False,
        "evidence":"Primary-only causal motion anchors. Native crops 320/640, two actual observations; no GT location or future observations.",
        "limits":"No automatic spare-ball identity proof; no new labels. Baseline and candidate use the SAME decoded pixels, not cached JPEG inference."})
    config = replace(configuration.ball_detector,checkpoint_path=str(CHECKPOINT),
                     inference_resolution=896,threshold=.05,class_thresholds={0:.05},tiled_class_ids=[])
    detector = RFDETRDetector(config)
    verifier = BallCropVerifier(
        ROOT/"models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt",
        ROOT/"models/pretrained/resnet18-f37072fd.pth",
        expected_head_sha256="7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54",
        expected_backbone_sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
    capture = cv2.VideoCapture(str(VIDEO))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width,height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        raise ValueError("Source FPS unavailable")
    recovery = MotionDetailRecovery(width,height,policy=policy)
    trackers = [BallTracker(configuration.ball_tracking,frame_width=width,frame_height=height) for _ in range(2)]
    raw_streams,tracked_streams = [[],[]],[[],[]]
    writer = cv2.VideoWriter(str(OUT/"comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1280,400))
    if not writer.isOpened():
        raise RuntimeError("Preview writer failed")
    prior = None
    cuts,additions,crop_calls = [],[],0
    index = 0
    started = time.monotonic()
    try:
        while True:
            ok,frame = capture.read()
            if not ok:
                break
            timestamp = index/fps
            gray = cv2.cvtColor(cv2.resize(frame,(64,36)),cv2.COLOR_BGR2GRAY)
            cut = prior is not None and float(np.abs(gray.astype(float)-prior.astype(float)).mean()) > 30
            prior = gray
            if cut:
                cuts.append(index)
                trackers = [BallTracker(configuration.ball_tracking,frame_width=width,frame_height=height) for _ in range(2)]
            primary = [p for p in rows(detector,frame,index,timestamp) if p["score"] >= policy.primary_floor]
            def observe_crops(predicted, frame=frame, index=index, timestamp=timestamp):
                nonlocal crop_calls
                crop_calls += 1
                views = []
                for size in (320,640):
                    sx,sy = min(size,width),min(size,height)
                    left = max(0,min(width-sx,round(predicted[0]-sx/2)))
                    top = max(0,min(height-sy,round(predicted[1]-sy/2)))
                    proposed = rows(detector,frame[top:top+sy,left:left+sx],index,timestamp,left,top)
                    candidates = [p for p in proposed if p["score"] >= policy.recovery_floor]
                    scores = verifier.score_boxes(frame,[p["bbox"] for p in candidates])
                    score_lookup = {tuple(p["bbox"]):s for p,s in zip(candidates,scores,strict=True)}
                    views.append([dict(p,crop_verifier_ball_score=score_lookup.get(tuple(p["bbox"]))) for p in proposed])
                return views
            candidate = recovery.update(primary,timestamp=timestamp,observe_crops=observe_crops,cut=cut)
            if candidate and any("motion_detail" in p for p in candidate):
                additions.extend(candidate)
            panels = []
            for branch,(observations,label) in enumerate(((primary,"CURRENT BASELINE"),(candidate,"BOUNDED MOTION DETAIL"))):
                raw_streams[branch].extend(observations)
                tracked = track_rows(trackers[branch],observations,index,timestamp)
                tracked_streams[branch].extend(tracked)
                preview = cv2.resize(frame,(640,360))
                for p in tracked:
                    x,y,w,h = p["bbox"]
                    cx,cy = round((x+w/2)*640/width),round((y+h/2)*360/height)
                    cv2.circle(preview,(cx,cy),max(6,round(max(w*640/width,h*360/height)/2)+3),
                               (255,0,255) if branch==0 else (255,255,0),2)
                panel = np.full((400,640,3),20,dtype=np.uint8)
                panel[40:,:] = preview
                cv2.putText(panel,f"{label}  f{index}  {timestamp:.2f}s",(8,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
                panels.append(panel)
            writer.write(np.hstack(panels))
            index += 1
            if index%100 == 0:
                print(f"Frames {index}; recovered observations {len(additions)}; ROI searches {crop_calls}",flush=True)
    finally:
        capture.release()
        writer.release()
    mapping = {im["source_frame_index"]:im["id"] for im in coco["images"]}
    report = {"decoded_frames":index,"fps":fps,"cuts":cuts,"crop_search_frames":crop_calls,
        "new_observations":len(additions),"elapsed_seconds":time.monotonic()-started,"results":{}}
    for branch,name in enumerate(("baseline","candidate")):
        for level,stream in (("observations",raw_streams[branch]),("tracked",tracked_streams[branch])):
            _write_json_atomic(OUT/f"{name}.{level}.json",stream)
            sampled = [dict(p,image_id=mapping[p["image_id"]]) for p in stream if p["image_id"] in mapping]
            report["results"][f"{name}_{level}"] = evaluate_ball_predictions(coco,sampled,thresholds=[.01])["best"]
    _write_json_atomic(OUT/"new-observations.json",additions)
    report["limits"] = ["Only 140 reviewed frames scored; the other decoded frames lack ground truth.",
        "Reused development clip, not a fresh match; no claim of overall accuracy from observation counts.",
        "No synthetic positions output; no automatic active/spare-ball identity guarantee."]
    _write_json_atomic(OUT/"report.json",report)
    assert all(sha256_file(Path(p))==h for p,h in protected.items())
    print({name:{k:row[k] for k in ("true_positives","false_positives","false_negatives")}
           for name,row in report["results"].items()},flush=True)


if __name__ == "__main__":
    main()
