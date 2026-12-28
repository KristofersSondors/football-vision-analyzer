"""Audit all provisional throw-in circles at five-frame intervals."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'data/annotations/ball-france-2min-full-20260928-pending-v1'
LABELS=ROOT/'outputs/two-minute-france-20260928/assistant-throwin-358-857-unapproved.json'
OUT=ROOT/'outputs/two-minute-france-20260928/assistant-throwin-crops'


def main():
    data=json.loads(LABELS.read_text())
    images={im['id']:im for im in json.loads((BATCH/'annotations.coco.json').read_text())['images']}
    OUT.mkdir(exist_ok=True)
    panels=[]
    for image_id in range(358,858,5):
        decision=data['rows'][str(image_id)]['decision']
        if not decision or not decision['bbox']:continue
        im=images[image_id]
        pixels=cv2.imread(str(BATCH/'images'/im['file_name']))
        x,y,w,h=decision['bbox']
        cx,cy=round(x+w/2),round(y+h/2)
        left=max(0,min(1280-80,cx-40));top=max(0,min(720-80,cy-40))
        crop=pixels[top:top+80,left:left+80]
        panel=np.zeros((330,320,3),np.uint8)
        panel[10:330]=cv2.resize(crop,(320,320),interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(panel,(round(4*(x-left)),round(10+4*(y-top))),
                      (round(4*(x+w-left)),round(10+4*(y+h-top))),(255,0,255),2)
        cv2.putText(panel,f"id {image_id}",(4,20),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
        panels.append(panel)
    for index in range(0,len(panels),16):
        page=panels[index:index+16]
        page += [np.zeros_like(panels[0])]*(16-len(page))
        output=OUT/f"draft-crops-{index//16+1:02d}.jpg"
        cv2.imwrite(str(output),np.vstack([np.hstack(page[i:i+4]) for i in range(0,16,4)]))
        print(output)


if __name__=='__main__':main()
