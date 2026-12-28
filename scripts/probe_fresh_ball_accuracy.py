"""Development-only confidence/detail ablation. Never changes production settings."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/confidence-detail-20260923'
MODELS = {
    'current': 'models/checkpoints/rfdetr-small-football-ball-v3-dev-896/checkpoint_final_epoch_9.pth',
    'candidate': 'models/checkpoints/rfdetr-small-reviewed-fresh-200-v1/checkpoint_best_total.pth',
}
CASES = [('current',896,False),('candidate',896,False),
         ('current',1280,False),('candidate',1280,False),('current',896,True)]
THRESHOLDS = [0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.65,0.7,0.74,0.8,0.85,0.9,0.95]

def summarize(reports):
    reference = next(iter(reports.values()))
    result = {}
    keys = ('confidence_threshold','true_positives','false_positives','false_negatives','precision','recall','f1')
    for name, report in reports.items():
        for field in ('annotation_sha256','dataset','evaluation_protocol','split'):
            if report[field] != reference[field]:
                raise ValueError(f'Comparison mismatch: {field}')
        row = {'best_f1':{k:report['best'][k] for k in keys}}
        for budget in (0,1,3):
            eligible=[r for r in report['threshold_sweep'] if r['false_positives'] <= budget]
            best=max(eligible,key=lambda r:(r['true_positives'],-r['false_positives'],r['confidence_threshold'])) if eligible else None
            row[f'fp_budget_{budget}']={k:best[k] for k in keys} if best else None
        result[name]=row
    return {'results':result,'production_changed':False,
            'limitation':'Thresholds selected on repeatedly used Chelsea development validation; not a final test or proof of cross-match generalization.'}

def main():
    OUT.mkdir(exist_ok=False)
    reports={}
    try:
        for model,resolution,tiled in CASES:
            name=f'{model}-{resolution}'+('-tiled' if tiled else '')
            (OUT/'status.json').write_text(json.dumps({'status':'running','phase':name}))
            config='configs/ball-resolution-probe-tiled-896.json' if tiled else 'configs/chelsea-trained-ball-v3-validation.json'
            command=[sys.executable,'-u','scripts/evaluate_ball_detector.py','--config',config,
                     '--dataset-dir','data/processed/football-ball-reviewed-fresh-200-v1',
                     '--output-dir',str(OUT/name),'--checkpoint',MODELS[model],
                     '--resolution',str(resolution),'--split','valid','--thresholds',*map(str,THRESHOLDS)]
            with (OUT/f'{name}.log').open('w',encoding='utf-8') as log:
                subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            reports[name]=json.loads((OUT/name/'report.json').read_text())
            (OUT/'comparison.json').write_text(json.dumps(summarize(reports),indent=2))
            print(f'{name} complete',flush=True)
        (OUT/'status.json').write_text(json.dumps({'status':'completed','cases':len(reports)}))
    except Exception as exc:
        (OUT/'status.json').write_text(json.dumps({'status':'failed','error':str(exc)}))
        raise

if __name__ == '__main__':
    main()
