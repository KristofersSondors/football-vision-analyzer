"""Render every night-start detector proposal for direct visual inspection."""
import json
from pathlib import Path
import cv2
import numpy as np
from check_cross_footage_contact import OUT

def main():
    results=json.loads((OUT/'results.json').read_text())['cases']
    job=Path(results['night-0.40']['job'])
    manifest=json.loads((job/'manifest.json').read_text())
    cap=cv2.VideoCapture(manifest['source_video'])
    panels=[]
    for line in (job/'raw-detections.jsonl').read_text().splitlines():
        row=json.loads(line)
        for d in row['detections']:
            if d['label']!='ball': continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,row['frame_index']); ok,im=cap.read(); assert ok
            b=d['bbox'];cx=round((b['x1']+b['x2'])/2);cy=round((b['y1']+b['y2'])/2)
            x=max(0,min(im.shape[1]-160,cx-80));y=max(0,min(im.shape[0]-160,cy-80))
            crop=im[y:y+160,x:x+160].copy()
            cv2.rectangle(crop,(round(b['x1'])-x-2,round(b['y1'])-y-2),(round(b['x2'])-x+2,round(b['y2'])-y+2),(255,0,255),1)
            p=np.zeros((350,320,3),np.uint8);p[30:]=cv2.resize(crop,(320,320))
            cv2.putText(p,f"{row['frame_index']} conf {d['confidence']:.3f}",(4,20),0,.5,(255,255,255),1)
            panels.append(p)
    cap.release()
    panels += [np.zeros_like(panels[0])]*((-len(panels))%3)
    cv2.imwrite(str(OUT/'night-start-proposals.jpg'),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels),3)]))

if __name__=='__main__':main()
