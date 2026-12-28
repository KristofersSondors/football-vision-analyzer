"""Render context and native-detail crop sheets for actual visual review."""
import json
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'data/annotations/review-1000-20260928/amateur-01'
OUT=ROOT/'outputs/review-1000-20260928/visibility-amateur-01'
def main():
    OUT.mkdir(exist_ok=True)
    data=json.loads((BATCH/'annotations.coco.json').read_text())
    drafts=json.loads((BATCH/'review-drafts.json').read_text())['drafts']
    reviews=json.loads((BATCH/'review-state.json').read_text())['reviews'] if (BATCH/'review-state.json').exists() else {}
    panels=[];ids=[]
    for im in data['images']:
        key=str(im['id'])
        if key in reviews or key not in drafts:continue
        frame=cv2.imread(str(BATCH/'images'/im['file_name']))
        x,y,w,h=drafts[key]['bbox'];cx=round(x+w/2);cy=round(y+h/2)
        left=max(0,min(frame.shape[1]-100,cx-50));top=max(0,min(frame.shape[0]-100,cy-50))
        patch=frame[top:top+100,left:left+100]
        panel=np.zeros((360,300,3),np.uint8)
        panel[25:160]=cv2.resize(frame,(300,135))
        detail=cv2.resize(patch,(200,200),interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(detail,(round(2*(x-left)),round(2*(y-top))),
                      (round(2*(x+w-left)),round(2*(y+h-top))),(255,0,255),1)
        panel[160:360,50:250]=detail
        cv2.putText(panel,f'ID {key} ball {w:.0f}x{h:.0f}',(5,19),0,.5,(255,255,255),1)
        panels.append(panel);ids.append(im['id'])
    for start in range(0,len(panels),12):
        group=panels[start:start+12];group += [np.zeros_like(panels[0])]*((-len(group))%3)
        cv2.imwrite(str(OUT/f'sheet-{start//12}.jpg'),np.vstack([np.hstack(group[i:i+3]) for i in range(0,len(group),3)]))
    (OUT/'inspected-candidates.json').write_text(json.dumps(dict(ids=ids,preserved_reviews=list(reviews)),indent=2))
    print('candidates',ids)
if __name__=='__main__':main()
