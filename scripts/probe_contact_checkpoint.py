"""Bounded confidence/detail evaluation of the contact checkpoint; never deploy."""
import json
import subprocess
import sys
from pathlib import Path
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/contact-confidence-20260924'

def main():
    OUT.mkdir(exist_ok=False)
    try:
        for resolution in (896,1280):
            _write_json_atomic(OUT/'status.json',{'status':'running','resolution':resolution})
            with (OUT/f'{resolution}.log').open('w') as log:
                subprocess.run([sys.executable,'-u','scripts/evaluate_ball_detector.py',
                    '--config','configs/chelsea-trained-ball-v3-validation.json',
                    '--dataset-dir','data/processed/football-ball-contact-v1',
                    '--checkpoint','models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth',
                    '--output-dir',str(OUT/str(resolution)),'--resolution',str(resolution),
                    '--split','valid','--thresholds','.1','.2','.3','.4','.5','.55','.6','.65','.7','.74','.8','.9'],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        _write_json_atomic(OUT/'status.json',{'status':'completed','production_changed':False})
    except Exception as exc:
        _write_json_atomic(OUT/'status.json',{'status':'failed','error':str(exc)})
        raise

if __name__=='__main__':main()
