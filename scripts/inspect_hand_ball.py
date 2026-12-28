"""Zoom a fixed sideline throw-in area across consecutive frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--end',type=int,required=True)
    p.add_argument('--stride',type=int,default=5)
    p.add_argument('--x',type=int,default=100)
    p.add_argument('--y',type=int,default=285)
    p.add_argument('--size',type=int,default=90)
    args=p.parse_args()
    images={i['id']:i for i in json.loads((args.batch/'annotations.coco.json').read_text())['images']}
    args.output.mkdir(parents=True,exist_ok=True)
    panels=[]
    for image_id in range(args.start,args.end+1,args.stride):
        im=images[image_id]
        pixels=cv2.imread(str(args.batch/'images'/im['file_name']))
        crop=pixels[args.y:args.y+args.size,args.x:args.x+args.size]
        panel=np.zeros((380,360,3),np.uint8)
        panel[20:380]=cv2.resize(crop,(360,360),interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel,f"id {image_id}",(5,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        panels.append(panel)
    for index in range(0,len(panels),16):
        page=panels[index:index+16]
        page += [np.zeros_like(panels[0])]*(16-len(page))
        out=args.output/f"hands-{index//16+1:02d}.jpg"
        cv2.imwrite(str(out),np.vstack([np.hstack(page[i:i+4]) for i in range(0,16,4)]))
        print(out)

if __name__=='__main__':main()
