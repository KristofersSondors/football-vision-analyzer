"""Keeper close-up diagnostic. Manual ROI, no automatic labels or production edits."""
import json
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.review import _write_json_atomic
from probe_night_field_acquisition import associate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-hand-detail-20260925'
SOURCE=ROOT/'outputs/zoom-cross-video-20260925/night-active-36s.mkv'
ROI=(2770,550,256,256)

def main():
    OUT.mkdir(exist_ok=False)
    config=load_config(ROOT/'outputs/zoom-cross-video-20260925/night.json')
    cfg=replace(config.ball_detector,checkpoint_path=str(ROOT/config.ball_detector.checkpoint_path),
                inference_resolution=896,threshold=.3,class_thresholds={0:.3},tiled_class_ids=[])
    detector=create_detector(cfg);cap=cv2.VideoCapture(str(SOURCE));rows=[]
    cap.set(cv2.CAP_PROP_POS_FRAMES,40)
    x,y,w,h=ROI
    for f in range(40,150):
        ok,im=cap.read();assert ok
        crop=im[y:y+h,x:x+w].copy();proposals=[]
        for d in detector.detect(crop,frame_index=f,timestamp_seconds=f/25):
            b=d.bbox
            proposals.append({'bbox':[b.x1+x,b.y1+y,b.width,b.height],'confidence':d.confidence})
        if proposals:
            ids=cv2.dnn.NMSBoxes([p['bbox'] for p in proposals],[p['confidence'] for p in proposals],.3,.3)
            proposals=[proposals[int(i)] for i in np.asarray(ids).reshape(-1)]
        rows.append({'frame':f,'proposals':proposals})
        if f%10==0 or f==149:
            panel=np.zeros((542,1024,3),np.uint8)
            panel[30:,:512]=cv2.resize(crop,(512,512))
            for p in proposals:
                bx,by,bw,bh=p['bbox']
                cv2.rectangle(crop,(round(bx-x),round(by-y)),(round(bx+bw-x),round(by+bh-y)),(255,0,255),1)
                cv2.putText(crop,f'{p["confidence"]:.2f}',(round(bx-x),round(by-y)-4),0,.35,(255,255,255),1)
            panel[30:,512:]=cv2.resize(crop,(512,512))
            cv2.putText(panel,f'frame {f}: unmarked | proposed (NOT VERIFIED)',(8,22),0,.6,(255,255,255),1)
            cv2.imwrite(str(OUT/f'keeper-{f:03d}.jpg'),panel)
            print(f'frame {f}: {len(proposals)} proposals',flush=True)
    cap.release()
    paths=associate(rows)
    kept=[p for p in paths if len(p)>=3 and max(d['confidence'] for d in p)>=.5]
    _write_json_atomic(OUT/'report.json',{'source':str(SOURCE),'roi_xywh':ROI,'checkpoint':cfg.checkpoint_path,
        'frames':rows,'tracklets':kept,'production_changed':False,'human_approved':False,
        'filter_audit':{'minimum_confidence':config.ball_tracking.minimum_confidence,
        'upper_body_threshold':config.ball_tracking.low_confidence_player_overlap_threshold,
        'conclusion':'Upper-body overlap cannot additionally reject a candidate already above this minimum confidence.'},
        'limitations':'Manually selected keeper ROI. Proposals are not approved labels. Counts do not establish correct ball identity.'})
    _write_json_atomic(OUT/'status.json',{'status':'completed','frames':110,
        'frames_with_proposal':sum(bool(r['proposals']) for r in rows),'tracklet_lengths':[len(p) for p in kept]})
    print((OUT/'status.json').read_text(),flush=True)

if __name__=='__main__':main()
