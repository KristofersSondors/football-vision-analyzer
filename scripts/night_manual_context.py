"""Render source pixels for manual ball inspection; does not label anything."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/ball-fresh-soccertrack-100-v1'
OUT = ROOT / 'outputs/fresh-hardcase-pool-v1/night-manual'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--burst', type=int)
    p.add_argument('--crop', nargs=4, type=int)
    p.add_argument('--scale', type=int, default=1)
    p.add_argument('--context', type=float)
    p.add_argument('--image-id', type=int)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    data = json.loads((BATCH / 'annotations.coco.json').read_text())
    if a.image_id is not None:
        item = next(i for i in data['images'] if i['id'] == a.image_id)
        im = cv2.imread(str(BATCH/'images'/item['file_name']))
        x,y,w,h = a.crop
        cv2.imwrite(str(OUT/f"single-{a.image_id}-{x}-{y}.jpg"), cv2.resize(im[y:y+h,x:x+w],None,fx=a.scale,fy=a.scale,interpolation=cv2.INTER_NEAREST))
    elif a.context is not None:
        cap = cv2.VideoCapture(data['info']['parent_source_video'])
        panels = []
        x,y,w,h = a.crop
        for t in np.arange(a.context-2,a.context+2.1,.5):
            cap.set(cv2.CAP_PROP_POS_MSEC, t*1000)
            ok, im = cap.read()
            assert ok
            crop = im[y:y+h,x:x+w]
            tile = np.zeros((h+30,w,3),np.uint8)
            tile[30:] = crop
            cv2.putText(tile,f'{t:.2f}s origin {x},{y}',(5,22),0,.6,(255,255,255),1)
            panels.append(tile)
        cap.release()
        panels.append(np.zeros_like(panels[0]))
        cv2.imwrite(str(OUT/f'context-{a.context}.jpg'),np.vstack([np.hstack(panels[k:k+2]) for k in range(0,10,2)]))
    elif a.burst is None:
        for item in data['images'][::10]:
            im = cv2.imread(str(BATCH / 'images' / item['file_name']))
            cv2.imwrite(str(OUT / f"overview-{item['id']}.jpg"), cv2.resize(im, (1920,953)))
    else:
        panels = []
        x,y,w,h = a.crop
        for item in data['images'][(a.burst-1)*10:a.burst*10]:
            im = cv2.imread(str(BATCH / 'images' / item['file_name']))
            crop = im[y:y+h,x:x+w]
            tile = np.zeros((h+30,w,3),np.uint8)
            tile[30:] = crop
            cv2.putText(tile,f"I{item['id']} origin {x},{y}",(5,22),0,.6,(255,255,255),1)
            panels.append(cv2.resize(tile,None,fx=a.scale,fy=a.scale,interpolation=cv2.INTER_NEAREST))
        cv2.imwrite(str(OUT / f'burst-{a.burst}-{x}-{y}.jpg'), np.vstack([np.hstack(panels[k:k+2]) for k in range(0,10,2)]))

if __name__ == '__main__':
    main()
