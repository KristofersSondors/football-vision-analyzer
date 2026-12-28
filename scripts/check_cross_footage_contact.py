"""Frozen 0.40 vs 0.55 continuation diagnostic; no production changes."""
import copy
import json
from pathlib import Path
from football_vision.common.config import load_config
from football_vision.pipeline import run_analysis
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/contact-cross-footage-20260924'


def main():
    OUT.mkdir(exist_ok=False)
    candidate = json.loads((ROOT/'outputs/continuous-ball-20260923/candidate-continuation-040.json').read_text())
    sources = {
        'night': ('configs/soccertrack-117092-baseline.json', 'data/external/soccertrack-v2/117092-mot/117092.mp4'),
        'amateur': ('configs/amateur-baseline.json', 'data/samples/amateur-game-38m39s-60s.mp4')}
    results = {}
    try:
        for match, (config_path, source) in sources.items():
            for threshold in (.4,.55):
                name = f'{match}-{threshold:.2f}'
                config = json.loads((ROOT/config_path).read_text())
                config['ball_detector'] = copy.deepcopy(candidate['ball_detector'])
                config['ball_tracking'] = copy.deepcopy(candidate['ball_tracking'])
                config['ball_tracking']['minimum_confidence'] = threshold
                config['processing'] = {'max_frames':150,'every_n_frames':1,'save_raw_detections':True}
                config['output_root'] = str(OUT/name)
                config.setdefault('render',{}).update(enabled=True,show_ball_trail=True)
                path = OUT/f'{name}.json'
                _write_json_atomic(path,config)
                _write_json_atomic(OUT/'status.json',{'status':'running','phase':name,'completed':len(results)})
                job = run_analysis(ROOT/source,load_config(path))
                frames = set()
                for line in (job/'detections.jsonl').read_text().splitlines():
                    row=json.loads(line)
                    if row['label']=='ball' and row.get('track_id') is not None:
                        frames.add(row['frame_index'])
                results[name]={'job':str(job),'track_frames':sorted(frames),'coverage':len(frames),'processed_frames':150}
                _write_json_atomic(OUT/'results.json',{'cases':results,'production_changed':False,
                    'limitation':'Track presence only; no complete frame-level ground truth. Source matches have prior training exposure.'})
                print(name,len(frames),flush=True)
        _write_json_atomic(OUT/'status.json',{'status':'completed','cases':len(results)})
    except Exception as exc:
        _write_json_atomic(OUT/'status.json',{'status':'failed','error':str(exc)})
        raise


if __name__=='__main__':
    main()
