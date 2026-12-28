"""Inspect fresh training-source moments before publishing human-review drafts."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/night-contact-20260924'
SOURCE=ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4'
HASH='a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44'

def main():
    OUT.mkdir(exist_ok=True)
    times=[]
    for path in (ROOT/'data/annotations').glob('*/annotations.coco.json'):
        data=json.loads(path.read_text())
        info=data.get('info',{})
        if info.get('source_sha256')==HASH and info.get('parent_source_relation')!='derived_clip':
            times.extend(i['source_timestamp_seconds'] for i in data['images'] if 'source_timestamp_seconds' in i)
    anchors=[t for t in range(15,230) if all(abs(t-old)>2 for old in times)]
    chosen=[]
    for t in anchors:
        if all(abs(t-old)>=8 for old in chosen): chosen.append(t)
    cap=cv2.VideoCapture(str(SOURCE))
    for t in chosen:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read();assert ok
        cv2.imwrite(str(OUT/f'overview-{t}.jpg'),cv2.resize(im,(1920,953)))
    cap.release()
    (OUT/'discovery.json').write_text(json.dumps({'anchors':chosen,'existing_times':sorted(set(times))},indent=2))
    print(chosen)

if __name__=='__main__':main()
