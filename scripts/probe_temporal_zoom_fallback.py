"""Offline three-frame zoom gap filler, diagnostic only; never replaces observations."""
import json
import math
from dataclasses import replace
from pathlib import Path
import cv2
from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.review import _write_json_atomic
from inspect_continuous_ball_changes import tracks
from evaluate_continuous_hard_review import iou

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/temporal-zoom-fallback-20260925'

def center(box):return box[0]+box[2]/2,box[1]+box[3]/2

def coherent(boxes):
    """Bound displacement and scale; this is not proof of object identity."""
    for a,b in zip(boxes,boxes[1:]):
        if math.dist(center(a),center(b))>max(12,2*max(a[2],a[3],b[2],b[3])):return False
        ratio=(a[2]*a[3])/(b[2]*b[3])
        if not .5<=ratio<=2:return False
    return True

def main():
    OUT.mkdir(exist_ok=False)
    prior=json.loads((ROOT/'outputs/contact-confidence-20260924/tracking-result.json').read_text())
    original=tracks(prior['job']);full={}
    for f,d in original.items():
        b=d['bbox'];full[f]=[b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
    gaps=[f for f in range(1,299) if f not in full and any(0<f-p<=18 for p in full)]
    needed=sorted({t for f in gaps for t in (f-1,f,f+1)})
    cfg=load_config(ROOT/'outputs/contact-confidence-20260924/continuous-config.json').ball_detector
    cfg=replace(cfg,checkpoint_path=str(ROOT/cfg.checkpoint_path),inference_resolution=896,threshold=.5,class_thresholds={0:.5})
    detector=create_detector(cfg)
    cap=cv2.VideoCapture(str(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'));zoom={}
    try:
        for f in needed:
            anchors=[p for p in full if p<=f and f-p<=18]
            if not anchors:continue
            cx,cy=center(full[max(anchors)])
            x=max(0,min(1024,round(cx-128)));y=max(0,min(464,round(cy-128)))
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
            ds=detector.detect(im[y:y+256,x:x+256],frame_index=f,timestamp_seconds=f/30)
            if ds:
                d=max(ds,key=lambda d:d.confidence);b=d.bbox
                zoom[f]={'bbox':[b.x1+x,b.y1+y,b.width,b.height],'confidence':d.confidence}
            _write_json_atomic(OUT/'status.json',{'status':'running','frame':f,'inference_frames':len(needed)})
    finally:cap.release()
    added={}
    for f in gaps:
        if not all(t in zoom for t in (f-1,f,f+1)):continue
        if zoom[f]['confidence']<.74:continue
        boxes=[zoom[t]['bbox'] for t in (f-1,f,f+1)]
        if not coherent(boxes):continue
        # Where a neighboring full-frame observation exists, demand agreement.
        if any(t in full and math.dist(center(zoom[t]['bbox']),center(full[t]))>max(4,.5*math.hypot(full[t][2],full[t][3])) for t in (f-1,f+1)):continue
        added[f]=zoom[f]['bbox']
    merged={**full,**added}
    data=json.loads((ROOT/'data/annotations/ball-continuous-france-hard-33-v1/annotations.reviewed.coco.json').read_text())
    byid={a['image_id']:a['bbox'] for a in data['annotations']}
    labels={im['source_frame_index']:byid[im['id']] for im in data['images']}
    revised=json.loads((ROOT/'data/annotations/ball-france-frame274-boundary-v2/annotations.reviewed.coco.json').read_text())
    labels[274]=revised['annotations'][0]['bbox']
    scores={}
    for name,observations in [('full_frame',full),('guarded_fallback',merged)]:
        scores[name]={'correct':[f for f,b in labels.items() if f in observations and iou(observations[f],b)>=.5],
            'misplaced':[f for f,b in labels.items() if f in observations and iou(observations[f],b)<.5],
            'missing':[f for f in labels if f not in observations]}
    assert all(merged[f]==b for f,b in full.items())
    _write_json_atomic(OUT/'report.json',{'scores':scores,'added':added,'zoom_predictions':zoom,
        'original_coverage':len(full),'merged_coverage':len(merged),'production_changed':False,
        'limitations':'Offline future-frame lookahead. No existing boxes replaced. Three-frame agreement can still follow boots. Selected 33 development labels; additions outside them unverified. Source match used in training.'})
    _write_json_atomic(OUT/'status.json',{'status':'completed'})
    print({k:{m:len(v) for m,v in s.items()} for k,s in scores.items()},'added',sorted(added))

if __name__=='__main__':main()
