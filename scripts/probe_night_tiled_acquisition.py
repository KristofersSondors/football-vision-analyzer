"""Diagnostic tiled proposals only; no labels or production settings are changed."""
import json
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.detection.rfdetr import _tile_bounds
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/night-tiled-acquisition-20260925'
SOURCE = ROOT / 'outputs/zoom-cross-video-20260925/night-active-36s.mkv'

def main():
    OUT.mkdir(exist_ok=False)
    cfg = load_config(ROOT/'outputs/zoom-cross-video-20260925/night.json').ball_detector
    cfg = replace(cfg, checkpoint_path=str(ROOT/cfg.checkpoint_path), inference_resolution=896,
                  threshold=.3, class_thresholds={0:.3}, tiled_class_ids=[])
    detector = create_detector(cfg)
    cap = cv2.VideoCapture(str(SOURCE))
    results = []
    for f in range(0, 150, 10):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        assert ok
        proposals = []
        for grid in (2, 3):
            bounds = _tile_bounds(frame_width=im.shape[1], frame_height=im.shape[0],
                                  rows=grid, columns=grid, overlap_ratio=.1)
            for tile, (x1,y1,x2,y2) in enumerate(bounds):
                for d in detector.detect(im[y1:y2,x1:x2], frame_index=f, timestamp_seconds=f/25):
                    b = d.bbox
                    proposals.append({'grid':grid, 'tile':tile, 'confidence':d.confidence,
                                      'bbox':[b.x1+x1,b.y1+y1,b.width,b.height]})
        # Independent NMS per grid; retain all raw proposals in the report.
        kept = []
        for grid in (2,3):
            group = [p for p in proposals if p['grid']==grid]
            if group:
                indices = cv2.dnn.NMSBoxes([p['bbox'] for p in group],
                    [p['confidence'] for p in group], .3, .3)
                kept.extend(group[int(i)] for i in np.asarray(indices).reshape(-1))
        kept.sort(key=lambda p:p['confidence'], reverse=True)
        panels = []
        for rank,p in enumerate(kept[:12]):
            x,y,w,h = p['bbox']; cx,cy=x+w/2,y+h/2
            ox=max(0,min(im.shape[1]-100,round(cx-50)))
            oy=max(0,min(im.shape[0]-100,round(cy-50)))
            crop=im[oy:oy+100,ox:ox+100].copy()
            panel=np.zeros((235,400,3),np.uint8)
            panel[35:,:200]=cv2.resize(crop,(200,200))
            cv2.rectangle(crop,(round(x)-ox,round(y)-oy),(round(x+w)-ox,round(y+h)-oy),(255,0,255),1)
            panel[35:,200:]=cv2.resize(crop,(200,200))
            cv2.putText(panel,f'f{f} #{rank} {p["grid"]}x{p["grid"]} {p["confidence"]:.3f}',(5,23),0,.55,(255,255,255),1)
            panels.append(panel)
        if panels:
            panels += [np.zeros_like(panels[0])] * ((-len(panels))%3)
            cv2.imwrite(str(OUT/f'candidates-{f:03d}.jpg'),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels),3)]))
        results.append({'frame':f,'raw':proposals,'nms':kept})
        _write_json_atomic(OUT/'report.json',{'source':str(SOURCE),'checkpoint':cfg.checkpoint_path,
            'resolution':896,'threshold':.3,'frames':results,'production_changed':False,
            'limitations':'Sparse diagnostic; unlabeled proposals are not accuracy or tracked frames. Both grids tested on same frames.'})
        print(f'frame {f}: {len(kept)} proposals',flush=True)
    cap.release()
    _write_json_atomic(OUT/'status.json',{'status':'completed','sampled_frames':len(results)})

if __name__=='__main__':
    main()
