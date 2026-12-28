"""Count detector proposal coverage in visually verified ball windows."""

import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'data/annotations/ball-france-2min-full-20260928-pending-v1/annotations.coco.json').read_text())
by={}
for p in data['annotations']:by.setdefault(p['image_id'],[]).append(p)
windows=[('rolling',383,410,(20,125,305,365)),('hands',470,555,(105,160,295,325)),('ground',683,857,(115,175,290,345))]
for name,start,end,(left,right,top,bottom) in windows:
    missing=[];scores=[]
    for i in range(start,end+1):
        candidates=[p for p in by.get(i,[]) if left<=p['bbox'][0]<=right and top<=p['bbox'][1]<=bottom]
        if not candidates:missing.append(i)
        else:scores.append(max(p['score'] for p in candidates))
    print(name,'frames',end-start+1,'detector_covered',len(scores),'missing',len(missing),'score_min',min(scores) if scores else None,'missing_ids',missing[:60])
