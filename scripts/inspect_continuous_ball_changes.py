"""Render all candidate-only track frames for visual verification."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/continuous-ball-20260923'

def tracks(job):
    result={}
    for line in (Path(job)/'detections.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['label']=='ball' and row.get('track_id') is not None:
            result[row['frame_index']]=row
    return result

def main():
    report=json.loads((OUT/'comparison.json').read_text())['results']
    old=tracks(report['baseline']['job']); new=tracks(report['candidate-continuation-040']['job'])
    added=sorted(set(new)-set(old)); lost=sorted(set(old)-set(new))
    changed=[n for n in sorted(set(new)&set(old)) if abs(new[n]['bbox']['x1']-old[n]['bbox']['x1'])+abs(new[n]['bbox']['y1']-old[n]['bbox']['y1'])>15]
    selected=sorted(set(added+lost+changed))
    target=OUT/'visual-audit';target.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'))
    panels=[]
    for n in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES,n);ok,im=cap.read();assert ok
        row=new.get(n,old.get(n));b=row['bbox']
        cx=round((b['x1']+b['x2'])/2);cy=round((b['y1']+b['y2'])/2)
        x=max(0,min(im.shape[1]-100,cx-50));y=max(0,min(im.shape[0]-100,cy-50))
        crop=im[y:y+100,x:x+100].copy()
        cv2.rectangle(crop,(round(b['x1'])-x-2,round(b['y1'])-y-2),(round(b['x2'])-x+2,round(b['y2'])-y+2),(255,0,255),1)
        panel=np.zeros((230,200,3),np.uint8);panel[30:]=cv2.resize(crop,(200,200))
        label='ADDED' if n in added else ('LOST' if n in lost else 'SHIFT')
        cv2.putText(panel,f'{n} {label}',(4,20),0,.5,(255,255,255),1)
        panels.append(panel)
    cap.release()
    for start in range(0,len(panels),20):
        chunk=panels[start:start+20];chunk += [np.zeros_like(panels[0])]*(20-len(chunk))
        cv2.imwrite(str(target/f'sheet-{start//20+1}.jpg'),np.vstack([np.hstack(chunk[k:k+4]) for k in range(0,20,4)]))
    summary={'added_frames':added,'lost_frames':lost,'large_position_changes':changed,'sheets':(len(panels)+19)//20}
    (target/'index.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))

if __name__=='__main__':main()
