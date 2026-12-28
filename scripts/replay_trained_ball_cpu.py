"""Matched decoded-video replay of a trained checkpoint, leaving CUDA to training."""
import os
import sys

if "--cuda" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"]="0"

import argparse
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from run_motion_detail_replay import rows, track_rows

from football_vision.common.config import load_config
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.tracking import BallTracker
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--checkpoint-sha256",required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--cuda",action="store_true",help="Use only after training/evaluation releases the GPU")
    args=parser.parse_args()
    out=args.output_dir.resolve()
    out.mkdir(exist_ok=False,parents=True)
    checkpoint=args.checkpoint.resolve()
    if sha256_file(checkpoint)!=args.checkpoint_sha256:
        raise ValueError("Trained checkpoint differs from expected weights")
    video=ROOT/"data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
    labels=ROOT/"data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json"
    cached=ROOT/"outputs/experiments/motion-detail-replay-v1/baseline.observations.json"
    evidence=ROOT/"outputs/experiments/motion-detail-replay-v1/frozen-policy.json"
    frozen=json.loads(evidence.read_text())["protected_inputs"]
    if sha256_file(video)!=frozen[str(video)] or sha256_file(labels)!=frozen[str(labels)]:
        raise ValueError("Matched source/labels changed")
    baseline=json.loads(cached.read_text())
    by_frame={}
    for p in baseline:
        by_frame.setdefault(p["image_id"],[]).append(p)
    configuration=load_config(ROOT/"configs/ball-hf-full-1280-experimental.json")
    cfg=replace(configuration.ball_detector,checkpoint_path=str(checkpoint),inference_resolution=896,
                threshold=.5,class_thresholds={0:.5},tiled_class_ids=[])
    torch.set_num_threads(3)
    if not args.cuda and torch.cuda.is_available():
        raise ValueError("CPU replay may not compete with the training GPU")
    if args.cuda and not torch.cuda.is_available():
        raise ValueError("Requested GPU replay but CUDA is unavailable")
    detector=RFDETRDetector(cfg)
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    trackers=[BallTracker(configuration.ball_tracking,frame_width=width,frame_height=height) for _ in (0,1)]
    raw,tracked=[[],[]],[[],[]]
    writer=cv2.VideoWriter(str(out/"comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1280,400))
    if not writer.isOpened():
        raise RuntimeError("Video writer unavailable")
    index=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            timestamp=index/fps
            candidate=rows(detector,frame,index,timestamp)
            canvas=np.full((400,1280,3),20,np.uint8)
            for branch,observations in enumerate((by_frame.get(index,[]),candidate)):
                raw[branch].extend(observations)
                selected=track_rows(trackers[branch],observations,index,timestamp)
                tracked[branch].extend(selected)
                panel=cv2.resize(frame,(640,360))
                for p in selected:
                    x,y,w,h=p["bbox"]
                    center=(round((x+w/2)*640/width),round((y+h/2)*360/height))
                    cv2.circle(panel,center,7,(255,0,255) if branch==0 else (255,255,0),2)
                canvas[40:,branch*640:(branch+1)*640]=panel
                title="INCUMBENT" if branch==0 else "TRAINED CANDIDATE"
                cv2.putText(canvas,f"{title}  f{index}  {timestamp:.2f}s",(branch*640+8,25),
                            cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1)
            writer.write(canvas)
            index+=1
            if index%100==0:
                print(f"CPU trained replay {index} frames",flush=True)
    finally:
        cap.release()
        writer.release()
    coco=json.loads(labels.read_text())
    mapping={im["source_frame_index"]:im["id"] for im in coco["images"]}
    results={}
    for branch,name in enumerate(("incumbent","trained")):
        for level,stream in (("observations",raw[branch]),("tracked",tracked[branch])):
            _write_json_atomic(out/f"{name}.{level}.json",stream)
            sampled=[dict(p,image_id=mapping[p["image_id"]]) for p in stream if p["image_id"] in mapping]
            results[f"{name}_{level}"]=evaluate_ball_predictions(coco,sampled,thresholds=[.01])["best"]
    _write_json_atomic(out/"report.json",{"checkpoint":str(checkpoint),"checkpoint_sha256":args.checkpoint_sha256,
        "source_sha256":sha256_file(video),"annotation_sha256":sha256_file(labels),
        "baseline_cache_sha256":sha256_file(cached),"frames":index,"results":results,
        "candidate_device":"cuda" if args.cuda else "cpu",
        "limits":"Only 140 reviewed frames scored. Rest are unlabelled. Previously cached decoded-GPU incumbent, full-frame896, unchanged tracker settings. No motion-detail recovery, no interpolation, not fresh-match proof.",
        "production_changed":False,"test_opened":False})
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is needed to create the browser preview; raw video/report are preserved")
    subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-n","-i",
                    str(out/"comparison.mp4"),"-c:v","libx264","-crf","20","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(out/"comparison-browser.mp4")],check=True)
    print({name:[s[k] for k in ("true_positives","false_positives","false_negatives")]
           for name,s in results.items()},flush=True)


if __name__=="__main__":
    main()
