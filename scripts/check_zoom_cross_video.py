"""Frozen gap-fallback protocol on two additional development clips."""
import gc
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.review import _write_json_atomic
from football_vision.training.integrity import sha256_file
from inspect_continuous_ball_changes import tracks
from probe_temporal_zoom_fallback import center,coherent

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/zoom-cross-video-20260925'

def fallback(job,source,config_path):
    manifest=json.loads((job/'manifest.json').read_text());meta=manifest['video'];cuts=manifest['summaries'].get('scene_cut_frames',[])
    full={}
    for f,d in tracks(job).items():
        b=d['bbox'];full[f]=[b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
    gaps=[f for f in range(1,149) if f not in full and any(0<f-p<=18 for p in full)
          and not any(f-18<=c<=f+1 for c in cuts)]
    zoom={};needed=sorted({t for f in gaps for t in (f-1,f,f+1)})
    if needed:
        cfg=load_config(config_path).ball_detector
        cfg=replace(cfg,checkpoint_path=str(ROOT/cfg.checkpoint_path),inference_resolution=896,threshold=.5,class_thresholds={0:.5})
        detector=create_detector(cfg);cap=cv2.VideoCapture(str(source))
        for f in needed:
            anchors=[p for p in full if p<=f and f-p<=18]
            if not anchors:continue
            cx,cy=center(full[max(anchors)])
            x=max(0,min(meta['width']-256,round(cx-128)));y=max(0,min(meta['height']-256,round(cy-128)))
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
            ds=detector.detect(im[y:y+256,x:x+256],frame_index=f,timestamp_seconds=f/meta['fps'])
            if ds:
                d=max(ds,key=lambda d:d.confidence);b=d.bbox
                zoom[f]={'bbox':[b.x1+x,b.y1+y,b.width,b.height],'confidence':d.confidence}
        cap.release();del detector;gc.collect()
    added={}
    for f in gaps:
        if not all(t in zoom for t in (f-1,f,f+1)) or zoom[f]['confidence']<.74:continue
        if not coherent([zoom[t]['bbox'] for t in (f-1,f,f+1)]):continue
        if any(t in full and math.dist(center(zoom[t]['bbox']),center(full[t]))>max(4,.5*math.hypot(full[t][2],full[t][3])) for t in (f-1,f+1)):continue
        added[f]=zoom[f]['bbox']
    return {'job':str(job),'source':str(source),'source_sha256':sha256_file(source),'frames':150,
            'primary_coverage':len(full),'eligible_gaps':len(gaps),'added':added,
            'merged_coverage':len(full)+len(added),'zoom_predictions':zoom,'scene_cuts':cuts}

def sheets(name,result):
    cap=cv2.VideoCapture(result['source']);panels=[]
    for f,box in result['added'].items():
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(f));ok,im=cap.read();assert ok
        x,y,w,h=box;cx,cy=center(box)
        ox=max(0,min(im.shape[1]-120,round(cx-60)));oy=max(0,min(im.shape[0]-120,round(cy-60)))
        crop=im[oy:oy+120,ox:ox+120].copy()
        cv2.rectangle(crop,(round(x)-ox,round(y)-oy),(round(x+w)-ox,round(y+h)-oy),(255,0,255),1)
        p=np.zeros((270,240,3),np.uint8);p[30:]=cv2.resize(crop,(240,240))
        cv2.putText(p,f'{name} added {f}',(4,20),0,.5,(255,255,255),1);panels.append(p)
    cap.release()
    for start in range(0,len(panels),16):
        chunk=panels[start:start+16];chunk += [np.zeros_like(panels[0])]*((-len(chunk))%4)
        cv2.imwrite(str(OUT/f'{name}-additions-{start//16+1}.jpg'),np.vstack([np.hstack(chunk[i:i+4]) for i in range(0,len(chunk),4)]))

def main():
    OUT.mkdir(exist_ok=False)
    night=ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4';clip=OUT/'night-active-36s.mkv'
    # Lossless extraction preserves source pixel dimensions and avoids opening close-ups.
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-ss','36','-i',str(night),'-frames:v','150','-an','-c:v','ffv1',str(clip)],check=True)
    _write_json_atomic(OUT/'source-provenance.json',{'night_parent':str(night),'parent_sha256':sha256_file(night),'start_seconds':36,'frames':150,'encoding':'lossless FFV1, native resolution'})
    frozen=json.loads((ROOT/'outputs/contact-confidence-20260924/continuous-config.json').read_text())
    results={}
    for name,source,base in [('amateur',ROOT/'data/samples/amateur-game-38m39s-60s.mp4','configs/amateur-baseline.json'),('night',clip,'configs/soccertrack-117092-baseline.json')]:
        _write_json_atomic(OUT/'status.json',{'status':'running','phase':name+' primary'})
        config=json.loads((ROOT/base).read_text())
        config['ball_detector']=frozen['ball_detector'];config['ball_tracking']=frozen['ball_tracking']
        config['processing']={'max_frames':150,'every_n_frames':1,'save_raw_detections':True}
        config['output_root']=str(OUT/name);config.setdefault('render',{})['enabled']=True
        path=OUT/f'{name}.json';_write_json_atomic(path,config)
        with (OUT/f'{name}.log').open('w') as log:
            subprocess.run([sys.executable,'-m','football_vision.cli','analyze',str(source),'--config',str(path)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        jobs=list((OUT/name).glob('*/manifest.json'));assert len(jobs)==1
        _write_json_atomic(OUT/'status.json',{'status':'running','phase':name+' zoom fallback'})
        results[name]=fallback(jobs[0].parent,source,path);sheets(name,results[name])
        _write_json_atomic(OUT/'results.json',{'cases':results,'production_changed':False,
            'limitations':'Coverage only until additions verified. Both matches have training exposure. Fixed pixel crop and 18-frame window retained despite different resolution/fps; not normalized cross-camera geometry.'})
        print(name,'primary',results[name]['primary_coverage'],'added',len(results[name]['added']),flush=True)
    _write_json_atomic(OUT/'status.json',{'status':'completed'})

if __name__=='__main__':
    try:main()
    except Exception as exc:
        if OUT.exists():_write_json_atomic(OUT/'status.json',{'status':'failed','error':str(exc)})
        raise
