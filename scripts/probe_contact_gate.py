"""Replay ball tracking using cached accepted participants; require exact parity first."""
import json
from dataclasses import replace
from collections import defaultdict
from pathlib import Path
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.tracking import BallTracker
from football_vision.training.review import _write_json_atomic
from evaluate_continuous_hard_review import iou
from prepare_continuous_hard_review import DEST, OUT


def main():
    job = Path(json.loads((OUT/'comparison.json').read_text())['results']['candidate-continuation-040']['job'])
    manifest = json.loads((job/'manifest.json').read_text())
    config = load_config(OUT/'candidate-continuation-040.json')
    assert not config.ball_tracking.require_on_field_start
    assert not manifest['summaries']['scene_cut_frames']
    people = defaultdict(list)
    original = {}
    for line in (job/'detections.jsonl').read_text().splitlines():
        d = Detection.from_dict(json.loads(line))
        if d.label == 'ball' and d.track_id is not None:
            original[d.frame_index] = d
        elif d.label != 'ball' and d.field_filter_accepted:
            people[d.frame_index].append(d)
    raw = [json.loads(s) for s in (job/'raw-detections.jsonl').read_text().splitlines()]
    data = json.loads((DEST/'annotations.reviewed.coco.json').read_text())
    boxes = {a['image_id']:a['bbox'] for a in data['annotations']}
    truth = {im['source_frame_index']:boxes[im['id']] for im in data['images']}
    reports = {}
    cases = {'unchanged':{}, 'upper-body-074':{'low_confidence_player_overlap_threshold':.74},
             'floor-055':{'minimum_confidence':.55}}
    for name, overrides in cases.items():
        tracker = BallTracker(replace(config.ball_tracking, **overrides), frame_width=1280,frame_height=720)
        selected = {}
        for row in raw:
            frame = row['frame_index']
            balls = [Detection.from_dict(d) for d in row['detections'] if d['label']=='ball']
            result = tracker.update(balls,timestamp_seconds=row['timestamp_seconds'],participant_detections=people[frame])
            if result:
                selected[frame] = result[0]
        if name == 'unchanged':
            assert set(selected)==set(original), 'Cannot use non-equivalent replay'
            assert all(selected[f].bbox == original[f].bbox for f in selected)
        correct = []; wrong = []; missed = []
        for frame, box in truth.items():
            if frame not in selected:
                missed.append(frame); continue
            b = selected[frame].bbox
            (correct if iou([b.x1,b.y1,b.width,b.height],box)>=.5 else wrong).append(frame)
        reports[name] = {'tracked_frames':len(selected), 'correct':correct,'wrong':wrong,'missed':missed,
                         'overrides':overrides}
    _write_json_atomic(OUT/'contact-gate-probe.json', {'exact_replay_parity':True,'cases':reports,
        'production_changed':False,'limitation':'33 selected development frames, not generalization accuracy.'})
    for name,r in reports.items():
        print(name, {k:len(r[k]) for k in ('correct','wrong','missed')}, 'coverage',r['tracked_frames'],'wrong',r['wrong'])


if __name__=='__main__':
    main()
