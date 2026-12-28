"""Presentation-only render of cached current-model observations; no invented tracks."""
import hashlib
import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
JOB=ROOT/'outputs/preview-jobs-v3/20260904T194801Z-5c0b7c7d85'
OUT=ROOT/'outputs/showcase-current-v3'


def label(im,text,x,y,size=.6,color=(225,233,239),thickness=1):
    cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)


def main():
    manifest=json.loads((JOB/'manifest.json').read_text())
    source=Path(manifest['source_video'])
    checkpoint=ROOT/manifest['configuration']['ball_detector']['checkpoint_path']
    expected='5453ffaa2db5e99d69088419a451c9c35058be99bcb7a708e4b1fdf9cdbb8281'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=expected:
        raise ValueError('Current checkpoint hash differs')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=manifest['source_sha256']:
        raise ValueError('Source hash differs')
    records=defaultdict(list)
    raw=(JOB/'detections.jsonl').read_bytes()
    for line in raw.splitlines():
        row=json.loads(line); records[row['frame_index']].append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'football-vision-current-v3.mp4'
    if target.exists(): raise FileExistsError(target)
    intermediate=OUT/'render-intermediate.mp4'
    cap=cv2.VideoCapture(str(source))
    fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1600,900))
    if not writer.isOpened(): raise RuntimeError('Video writer unavailable')
    trail=[]; observed=0; count=0
    cyan=(208,213,86); pink=(221,98,255)
    try:
        for n in range(total):
            ok,frame=cap.read()
            if not ok: raise ValueError('Truncated source')
            canvas=np.full((900,1600,3),(24,19,13),np.uint8)
            label(canvas,'F V /',24,44,1,cyan,2)
            label(canvas,'FOOTBALL VISION ANALYZER',133,42,.76,thickness=2)
            label(canvas,'FRANCE  /  UNITED STATES',24,79,.55)
            label(canvas,'CURRENT MODEL   V3',1305,43,.55,cyan)
            label(canvas,'20-SECOND TRACKING PREVIEW',1305,76,.38)
            field=frame.copy()
            people=[r for r in records[n] if r['label']=='player' and r.get('track_id') is not None and r.get('participant_status')=='on_field']
            for r in people:
                b=r['bbox']; x1,y1,x2,y2=[round(b[k]) for k in ('x1','y1','x2','y2')]
                # Small corner brackets, no long distracting player trails.
                for x,y,sx,sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                    cv2.line(field,(x,y),(x+sx*6,y),cyan,1,cv2.LINE_AA)
                    cv2.line(field,(x,y),(x,y+sy*6),cyan,1,cv2.LINE_AA)
                label(field,str(r['track_id']),x1,max(12,y1-4),.32,cyan)
            balls=[r for r in records[n] if r['label']=='ball' and r.get('track_id') is not None]
            ball=max(balls,key=lambda r:r['confidence']) if balls else None
            if ball:
                observed+=1; b=ball['bbox']; cx=(b['x1']+b['x2'])/2; cy=(b['y1']+b['y2'])/2
                if trail and math.dist(trail[-1],(cx,cy))>90: trail=[]
                trail.append((cx,cy)); trail=trail[-9:]
                for a,z in zip(trail,trail[1:]): cv2.line(field,tuple(map(round,a)),tuple(map(round,z)),pink,2,cv2.LINE_AA)
                radius=max(10,round(max(b['x2']-b['x1'],b['y2']-b['y1'])/2)+5)
                cv2.circle(field,(round(cx),round(cy)),radius,(20,15,10),4,cv2.LINE_AA)
                cv2.circle(field,(round(cx),round(cy)),radius,pink,2,cv2.LINE_AA)
            else: trail=[]
            canvas[110:830,24:1304]=field
            cv2.rectangle(canvas,(1324,110),(1576,830),(35,29,21),-1)
            label(canvas,'BALL FOCUS',1342,143,.55,cyan)
            if ball:
                left=max(0,min(frame.shape[1]-120,round(cx)-60)); top=max(0,min(frame.shape[0]-120,round(cy)-60))
                focus=cv2.resize(frame[top:top+120,left:left+120],(216,216),interpolation=cv2.INTER_LINEAR)
                cv2.circle(focus,(round((cx-left)*1.8),round((cy-top)*1.8)),max(12,round(radius*1.8)),pink,2,cv2.LINE_AA)
                canvas[161:377,1342:1558]=focus
                label(canvas,'OBSERVED',1342,411,.65,pink,2)
                label(canvas,f'Model score  {ball["confidence"]:.2f}',1342,439,.43)
            else:
                label(canvas,'NO OBSERVATION',1342,259,.49,(155,162,175))
                label(canvas,'NOT DETECTED',1342,411,.59,(155,162,175),2)
                label(canvas,'No position invented',1342,439,.43)
            label(canvas,'ON-FIELD TRACKS',1342,510,.44,cyan)
            label(canvas,f'{len(people):02d}',1342,557,1.25,thickness=2)
            label(canvas,'Visible tracked people',1342,581,.39)
            label(canvas,'SOURCE TIME',1342,637,.44,cyan)
            label(canvas,f'{n/fps:05.2f} s',1342,678,.9,thickness=2)
            label(canvas,'Observed trail only',1342,739,.43)
            label(canvas,'No gap interpolation',1342,765,.43)
            label(canvas,'Experimental tracking',1342,803,.39,(150,157,169))
            cv2.rectangle(canvas,(24,850),(1576,854),(62,61,53),-1)
            cv2.rectangle(canvas,(24,850),(24+round(1552*(n+1)/total),854),cyan,-1)
            label(canvas,'V3 WEIGHTS  /  CACHED 896px INFERENCE  /  PRESENTATION RENDER',24,881,.43,(161,169,179))
            label(canvas,'Missing observations remain visible',1230,881,.4,(161,169,179))
            writer.write(canvas); count+=1
            if n in (90,300,510): cv2.imwrite(str(OUT/f'preview-{n}.jpg'),canvas)
    finally:
        writer.release(); cap.release()
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-n','-i',str(intermediate),'-c:v','libx264','-crf','19','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
    probe=cv2.VideoCapture(str(target))
    if int(probe.get(cv2.CAP_PROP_FRAME_COUNT))!=total: raise ValueError('Final frame count mismatch')
    probe.release()
    (OUT/'provenance.json').write_text(json.dumps({'source_job':str(JOB),'source_video':str(source),'checkpoint_sha256':expected,'detections_sha256':hashlib.sha256(raw).hexdigest(),'rendered_frames':count,'ball_observation_frames':observed,'fps':fps,'output':str(target),'new_inference':False,'note':'Cached autonomous v3 output, presentation-only; no accuracy claim; not the 1280 experiment or rejected candidate'},indent=2),encoding='utf-8')
    print(target)


if __name__=='__main__': main()
