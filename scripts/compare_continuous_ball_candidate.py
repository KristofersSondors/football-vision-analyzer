"""Bounded diagnostic video comparison; no accuracy claims without frame labels."""
import copy
import json
import time
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.pipeline import run_analysis

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/continuous-ball-20260923'

def main():
    OUT.mkdir(exist_ok=False)
    base=json.loads((ROOT/'configs/france-usa-trained-ball-v3-preview.json').read_text())
    candidate=json.loads((ROOT/'configs/ball-fresh-candidate-1280-development.json').read_text())
    source=ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'
    results={}
    try:
        for name in ('baseline','candidate-old-gates','candidate-continuation-040'):
            config=copy.deepcopy(base)
            config['output_root']=str(OUT/name)
            config['processing'].update(max_frames=300,every_n_frames=1,save_raw_detections=True)
            if name != 'baseline':
                config['ball_detector']=copy.deepcopy(candidate['ball_detector'])
            if name == 'candidate-continuation-040':
                config['ball_tracking']['minimum_confidence']=0.4
            path=OUT/f'{name}.json'
            path.write_text(json.dumps(config,indent=2))
            loaded=load_config(path)
            assert loaded.ball_tracking.high_confidence_start == 0.74
            assert loaded.ball_tracking.foot_zone_reacquisition_minimum_confidence == 0.74
            (OUT/'status.json').write_text(json.dumps({'status':'running','phase':name}))
            started=time.perf_counter()
            job=run_analysis(source,loaded)
            elapsed=time.perf_counter()-started
            frames=set()
            for line in (job/'detections.jsonl').read_text().splitlines():
                row=json.loads(line)
                if row['label']=='ball' and row.get('track_id') is not None:
                    frames.add(row['frame_index'])
            gaps=[]; gap=0
            for frame in range(300):
                if frame not in frames:
                    gap+=1
                elif gap:
                    gaps.append(gap);gap=0
            if gap:gaps.append(gap)
            results[name]={'job':str(job),'processed_frames':300,'frames_with_ball_track':len(frames),
                           'longest_untracked_gap_frames':max(gaps,default=0),'wall_seconds':elapsed,
                           'pipeline_fps':300/elapsed}
            (OUT/'comparison.json').write_text(json.dumps({
                'results':results,'production_changed':False,
                'limitation':'France source match was used for training. Diagnostic only; track presence is not correctness. Manually inspect boot/spare-ball locks and trajectories before adoption.'},indent=2))
            print(name,results[name],flush=True)
        (OUT/'status.json').write_text(json.dumps({'status':'completed','cases':3}))
    except Exception as exc:
        (OUT/'status.json').write_text(json.dumps({'status':'failed','error':str(exc)}))
        raise

if __name__=='__main__':
    main()
