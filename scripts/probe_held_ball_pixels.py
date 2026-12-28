"""List small bright blobs near the thrower's raised hands."""

import argparse
import json
from pathlib import Path

import cv2


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--start',type=int,default=470)
    p.add_argument('--end',type=int,default=570)
    p.add_argument('--stride',type=int,default=10)
    p.add_argument('--x0',type=int,default=105)
    p.add_argument('--x1',type=int,default=170)
    p.add_argument('--y0',type=int,default=290)
    p.add_argument('--y1',type=int,default=335)
    args=p.parse_args()
    images={im['id']:im for im in json.loads((args.batch/'annotations.coco.json').read_text())['images']}
    for image_id in range(args.start,args.end+1,args.stride):
        pixels=cv2.imread(str(args.batch/'images'/images[image_id]['file_name']))
        hsv=cv2.cvtColor(pixels[args.y0:args.y1,args.x0:args.x1],cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,(0,0,165),(179,95,255))
        n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask)
        parts=[]
        for j in range(1,n):
            x,y,w,h,area=map(int,stats[j])
            if 4<=area<=100 and 2<=w<=16 and 2<=h<=16:
                parts.append((x+args.x0,y+args.y0,w,h,area))
        print(image_id,parts)


if __name__=='__main__':main()
