"""Render the inspected throw-in with provisional per-frame ball circles."""

import json
from pathlib import Path

import cv2


ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'data/annotations/ball-france-2min-full-20260928-pending-v1'
LABELS=ROOT/'outputs/two-minute-france-20260928/assistant-throwin-358-857-unapproved.json'
OUTPUT=ROOT/'outputs/two-minute-france-20260928/assistant-throwin-358-857-unapproved.mp4'


def main():
    payload=json.loads(LABELS.read_text())
    source=json.loads((BATCH/'annotations.coco.json').read_text())
    images={im['id']:im for im in source['images']}
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    writer=cv2.VideoWriter(str(OUTPUT),cv2.VideoWriter_fourcc(*'mp4v'),60,(1280,720))
    if not writer.isOpened():raise OSError(OUTPUT)
    try:
        for image_id in range(358,858):
            image=images[image_id]
            frame=cv2.imread(str(BATCH/'images'/image['file_name']))
            decision=payload['rows'][str(image_id)]['decision']
            if decision and decision['bbox']:
                x,y,w,h=decision['bbox']
                center=(round(x+w/2),round(y+h/2))
                cv2.circle(frame,center,max(12,round(max(w,h)*1.5)),(0,255,255),2)
                label=decision['visibility'].replace('_',' ')
            else:
                label=decision['visibility'].replace('_',' ') if decision else 'UNDECIDED'
            cv2.rectangle(frame,(0,0),(650,38),(0,0,0),-1)
            cv2.putText(frame,f"FRAME {image_id}  {label}  PROVISIONAL / NOT TRAINING",(8,27),
                        cv2.FONT_HERSHEY_SIMPLEX,.68,(255,255,255),2)
            writer.write(frame)
    finally:
        writer.release()
    print(OUTPUT)


if __name__=='__main__':main()
