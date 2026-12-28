"""After GPU training, verify fresh model inference and the field-gated video pipeline."""
import gc
import json
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.common.config import load_config
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.evaluation.ball import evaluate_ball_predictions, evaluate_reviewed_ball_split
from football_vision.pipeline import run_analysis
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/experiments/precision-detail-runtime-20261026-v2"
WAIT=ROOT/"outputs/training-experiments/contact-focus-20261026-v1/status.json"


class NoPeople:
    name="person-pass-disabled-for-matched-ball-only-check"

    def detect(self,frame,*,frame_index,timestamp_seconds):
        return []


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    state={"status":"waiting","stage":"waiting_for_training_and_epoch_evaluation","test_opened":False,
           "default_changed":False,"training_labels_modified":False}
    def save():
        _write_json_atomic(OUT/"status.json",state)
    save()
    try:
        deadline=time.monotonic()+18000
        while True:
            progress=read_json(WAIT)
            if progress["status"]=="completed":
                break
            if progress["status"]=="failed":
                raise RuntimeError("Training/evaluation failed; inspect it before using GPU")
            if time.monotonic()>deadline:
                raise TimeoutError("Training did not release GPU within bounded wait")
            time.sleep(20)
        state.update(status="running",stage="fresh_image_inference")
        save()
        config_path=ROOT/"configs/ball-precision-detail-research-v1.json"
        config=load_config(config_path)
        wrapped=CorroboratedDetailDetector.from_config(config.ball_detector,config.corroborated_detail)
        reports={}
        for name,dataset in (("chelsea140",ROOT/"data/processed/football-ball-balanced-100-crops-v1"),
            ("external243",ROOT/"outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset")):
            report=evaluate_reviewed_ball_split(dataset,OUT/name,detector_config=config.ball_detector,
                detector=wrapped,thresholds=[.5],iou_threshold=.5)
            reports[name]=report
            print(name,{k:report["best"][k] for k in ("true_positives","false_positives","false_negatives")},flush=True)
        _write_json_atomic(OUT/"image-reports.json",{"reports":reports,"config_sha256":sha256_file(config_path),
            "checkpoint_bindings":config.to_dict()["corroborated_detail"],
            "field_filter_applied_in_image_test":False,"method":"Actual runtime adapter with fresh model inference, not cached splicing. Ground truth only used by evaluator.",
            "limits":"Reused development sets. Pipeline field gate checked separately. No new generalization claim."})
        del wrapped
        gc.collect()
        torch.cuda.empty_cache()
        state.update(stage="field_gated_video_pipeline")
        save()
        source=ROOT/"data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
        coco=read_json(ROOT/"data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
        if sha256_file(source)!=coco["info"]["source_sha256"]:
            raise ValueError("Video provenance changed")
        streams={}
        jobs={}
        mapping={im["source_frame_index"]:im["id"] for im in coco["images"]}
        for mode in ("baseline","candidate"):
            settings=replace(config,output_root=str(OUT/mode/"jobs"),
                corroborated_detail=replace(config.corroborated_detail,enabled=mode=="candidate"),
                processing=replace(config.processing,max_frames=700),tracking=replace(config.tracking,enabled=False),
                classification=replace(config.classification,enabled=False),global_analysis=replace(config.global_analysis,enabled=False),
                render=replace(config.render,show_untracked=False,show_player_trails=False))
            job=run_analysis(source,settings,detector=NoPeople())
            manifest=read_json(job/"manifest.json")
            if manifest["status"]!="succeeded":
                raise ValueError("Video pipeline failed")
            records=[json.loads(line) for line in (job/"detections.jsonl").read_text().splitlines()]
            records=[row for row in records if row["label"]=="ball" and row.get("track_id") is not None]
            stream=[]
            for row in records:
                b=row["bbox"]
                stream.append({"image_id":row["frame_index"],"category_id":1,"score":row["confidence"],
                    "bbox":[b["x1"],b["y1"],b["x2"]-b["x1"],b["y2"]-b["y1"]]})
            streams[mode]=stream
            jobs[mode]={"job":str(job),"manifest_sha256":sha256_file(job/"manifest.json"),
                "observations":len(stream),"sampled_metrics":evaluate_ball_predictions(coco,
                    [dict(p,image_id=mapping[p["image_id"]]) for p in stream if p["image_id"] in mapping],thresholds=[.01])["best"]}
            print(mode,{k:jobs[mode]["sampled_metrics"][k] for k in ("true_positives","false_positives","false_negatives")},flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        _write_json_atomic(OUT/"video-report.json",{"jobs":jobs,"field_filter_enabled":True,
            "on_field_start_required":True,"source_sha256":sha256_file(source),"reviewed_frames":140,
            "limits":"Ball-only controlled test. Person pass disabled. No accuracy guarantee on remaining 560 unlabeled frames, nor automatic spare-ball identity proof."})
        # Inspect every newly emitted tracked observation, without turning it into a label.
        existing={p["image_id"] for p in streams["baseline"]}
        additions=[p for p in streams["candidate"] if p["image_id"] not in existing]
        panels=[]
        cap=cv2.VideoCapture(str(source))
        for p in additions:
            cap.set(cv2.CAP_PROP_POS_FRAMES,p["image_id"])
            ok,frame=cap.read()
            if not ok:
                raise ValueError("Audit source frame missing")
            x,y,w,h=p["bbox"]
            panel=np.full((330,1000,3),22,np.uint8)
            for col,size in enumerate((320,96,96)):
                left=max(0,min(frame.shape[1]-size,round(x+w/2-size/2)))
                top=max(0,min(frame.shape[0]-size,round(y+h/2-size/2)))
                patch=frame[top:top+size,left:left+size].copy()
                if col!=1:
                    cv2.rectangle(patch,(round(x-left),round(y-top)),(round(x+w-left),round(y+h-top)),(255,0,255),1)
                panel[30:330,col*333:col*333+300]=cv2.resize(patch,(300,300),interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel,f"New tracked f{p['image_id']} score{p['score']:.2f}",(4,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            panels.append(panel)
        cap.release()
        for start in range(0,len(panels),4):
            cv2.imwrite(str(OUT/f"new-tracked-sheet-{start//4+1:02d}.png"),np.vstack(panels[start:start+4]))
        _write_json_atomic(OUT/"new-tracked-observations.json",additions)
        ffmpeg=shutil.which("ffmpeg")
        if ffmpeg:
            manifest=read_json(Path(jobs["candidate"]["job"])/"manifest.json")
            video=Path(manifest["outputs"]["annotated_video"])
            subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-n","-i",str(video),"-c:v","libx264",
                "-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"candidate-browser.mp4")],check=True)
        state.update(status="completed",stage="fresh_inference_and_video_verified",new_tracked_observations=len(additions))
    except BaseException as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


if __name__=="__main__":
    main()
