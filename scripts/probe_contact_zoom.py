"""Local-detail ablation; crop placement uses cached tracks, never human labels."""
import json
from dataclasses import replace
from pathlib import Path
import cv2
from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.review import _write_json_atomic
from inspect_continuous_ball_changes import tracks
from evaluate_continuous_hard_review import iou

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/contact-zoom-20260924'

def main():
    OUT.mkdir(exist_ok=False)
    prior=json.loads((ROOT/'outputs/contact-confidence-20260924/tracking-result.json').read_text())
    observations=tracks(prior['job'])
    labels=json.loads((ROOT/'data/annotations/ball-continuous-france-hard-33-v1/annotations.reviewed.coco.json').read_text())
    truth={a['image_id']:a['bbox'] for a in labels['annotations']}
    cfg=load_config(ROOT/'outputs/contact-confidence-20260924/continuous-config.json').ball_detector
    cfg=replace(cfg,checkpoint_path=str(ROOT/cfg.checkpoint_path),inference_resolution=896,threshold=.1,class_thresholds={0:.1})
    detector=create_detector(cfg)
    cap=cv2.VideoCapture(str(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'))
    rows=[]
    for im in labels['images']:
        n=im['source_frame_index']
        anchors=[f for f in observations if f<=n and n-f<=18]
        if not anchors:
            rows.append({'frame':n,'skipped':'no recent track'});continue
        anchor=observations[max(anchors)]['bbox']
        cx=(anchor['x1']+anchor['x2'])/2;cy=(anchor['y1']+anchor['y2'])/2
        cap.set(cv2.CAP_PROP_POS_FRAMES,n);ok,frame=cap.read();assert ok
        for size in (256,512):
            x=max(0,min(1280-size,round(cx-size/2)));y=max(0,min(720-size,round(cy-size/2)))
            detections=detector.detect(frame[y:y+size,x:x+size],frame_index=n,timestamp_seconds=n/30)
            predictions=[]
            for d in detections:
                b=d.bbox;box=[b.x1+x,b.y1+y,b.width,b.height]
                predictions.append({'bbox':box,'confidence':d.confidence,'iou':iou(box,truth[im['id']])})
            predictions.sort(key=lambda p:p['confidence'],reverse=True)
            rows.append({'frame':n,'size':size,'crop':[x,y,size,size],'anchor_frame':max(anchors),'predictions':predictions})
        _write_json_atomic(OUT/'status.json',{'status':'running','last_frame':n})
    cap.release()
    summary={}
    for size in (256,512):
        for threshold in (.3,.5,.74):
            correct=[];wrong=[];missing=[]
            for im in labels['images']:
                n=im['source_frame_index'];r=next((r for r in rows if r['frame']==n and r.get('size')==size),None)
                p=r['predictions'][0] if r and r['predictions'] else None
                if p is None or p['confidence']<threshold:missing.append(n)
                elif p['iou']>=.5:correct.append(n)
                else:wrong.append(n)
            summary[f'{size}-{threshold}']={'correct':correct,'wrong':wrong,'missing':missing}
    _write_json_atomic(OUT/'report.json',{'rows':rows,'summary':summary,'production_changed':False,
        'limitations':'Selected 33 development frames. Highest confidence per crop, not integrated temporal tracking. Crop location from current or previous cached track, never ground truth. No promotion based on this ablation.'})
    _write_json_atomic(OUT/'status.json',{'status':'completed'})
    print({k:{m:len(v) for m,v in r.items()} for k,r in summary.items()})

if __name__=='__main__':main()
