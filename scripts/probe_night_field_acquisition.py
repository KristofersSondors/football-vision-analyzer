"""Offline, manual-field-region diagnostic; never publishes labels or tracks."""
import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/night-field-acquisition-20260925'
SOURCE = ROOT/'outputs/zoom-cross-video-20260925/night-active-36s.mkv'
# Fixed region from the field overview, not a ground-truth ball trajectory.
# This is deliberately a scene-specific feasibility probe, not an automatic mask.
TILES = [(2000,450,512,512),(2400,450,512,512),(2800,450,512,512)]

def center(p):
    x,y,w,h=p['bbox']
    return x+w/2,y+h/2

def compatible(a,b):
    ratio=(a['bbox'][2]*a['bbox'][3])/(b['bbox'][2]*b['bbox'][3])
    return .5 <= ratio <= 2 and math.dist(center(a),center(b)) <= 24

def associate(frames):
    """Consecutive-only greedy tracklets; no interpolation or missing-ball labels."""
    paths=[]
    for row in frames:
        f=row['frame'];proposals=row['proposals']
        edges=[]
        for i,path in enumerate(paths):
            if path[-1]['frame']!=f-1:continue
            for j,p in enumerate(proposals):
                if compatible(path[-1],p):edges.append((math.dist(center(path[-1]),center(p)),i,j))
        used_paths=set();used_proposals=set()
        for _,i,j in sorted(edges):
            if i in used_paths or j in used_proposals:continue
            paths[i].append({'frame':f,**proposals[j]})
            used_paths.add(i);used_proposals.add(j)
        for j,p in enumerate(proposals):
            if j not in used_proposals:paths.append([{'frame':f,**p}])
    return paths

def main():
    OUT.mkdir(exist_ok=False)
    cfg=load_config(ROOT/'outputs/zoom-cross-video-20260925/night.json').ball_detector
    cfg=replace(cfg,checkpoint_path=str(ROOT/cfg.checkpoint_path),inference_resolution=896,
                threshold=.3,class_thresholds={0:.3},tiled_class_ids=[])
    detector=create_detector(cfg);cap=cv2.VideoCapture(str(SOURCE));frames=[]
    for f in range(150):
        ok,im=cap.read();assert ok
        candidates=[]
        for tile,(x,y,w,h) in enumerate(TILES):
            for d in detector.detect(im[y:y+h,x:x+w],frame_index=f,timestamp_seconds=f/25):
                b=d.bbox
                candidates.append({'bbox':[b.x1+x,b.y1+y,b.width,b.height],
                                   'confidence':d.confidence,'tile':tile})
        indices=cv2.dnn.NMSBoxes([p['bbox'] for p in candidates],
                                 [p['confidence'] for p in candidates],.3,.3) if candidates else []
        kept=[candidates[int(i)] for i in np.asarray(indices).reshape(-1)]
        frames.append({'frame':f,'raw':candidates,'proposals':kept})
        if f%10==0:
            print(f'frame {f}: {len(kept)} candidates',flush=True)
            _write_json_atomic(OUT/'status.json',{'status':'running','frame':f})
            crop=im[450:962,2000:3312].copy()
            for p in kept:
                x,y,w,h=p['bbox']
                cv2.rectangle(crop,(round(x)-2000,round(y)-450),(round(x+w)-2000,round(y+h)-450),(255,0,255),1)
                cv2.putText(crop,f'{p["confidence"]:.2f}',(round(x)-2000,round(y)-455),0,.4,(255,255,255),1)
            cv2.imwrite(str(OUT/f'field-{f:03d}.jpg'),crop)
    cap.release()
    paths=associate(frames)
    accepted=[p for p in paths if len(p)>=3 and max(d['confidence'] for d in p)>=.5]
    _write_json_atomic(OUT/'report.json',{'source':str(SOURCE),'checkpoint':cfg.checkpoint_path,
        'tiles_xywh':TILES,'frames':frames,'tracklets':accepted,'all_tracklet_lengths':[len(p) for p in paths],
        'production_changed':False,'human_approved':False,
        'limitations':'Manual scene-specific field region. Competing tracklets, not verified active-ball identity. Consecutive 24px/area-ratio gates are diagnostic, not calibrated physics. Offline retrospective confirmation.'})
    cap=cv2.VideoCapture(str(SOURCE));writer=cv2.VideoWriter(str(OUT/'preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1312,512))
    assert writer.isOpened()
    for f in range(150):
        ok,im=cap.read();assert ok
        crop=im[450:962,2000:3312].copy()
        cv2.putText(crop,f'EXPERIMENT - unverified candidates | frame {f}',(10,30),0,.65,(255,255,255),1)
        for i,path in enumerate(accepted):
            for p in path:
                if p['frame']!=f:continue
                cx,cy=center(p)
                cv2.circle(crop,(round(cx)-2000,round(cy)-450),12,(255,0,255),2)
                cv2.putText(crop,f'T{i} {p["confidence"]:.2f}',(round(cx)-1990,round(cy)-465),0,.45,(255,255,255),1)
        writer.write(crop)
    writer.release();cap.release()
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-i',str(OUT/'preview.mp4'),
                    '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'preview-browser.mp4')],check=True)
    _write_json_atomic(OUT/'status.json',{'status':'completed','tracklets':len(accepted),
        'candidate_frames':len({d['frame'] for p in accepted for d in p})})
    print('tracklet lengths',[len(p) for p in accepted],flush=True)

if __name__=='__main__':main()
