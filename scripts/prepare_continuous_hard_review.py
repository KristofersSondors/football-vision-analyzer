"""Render temporal context, then publish a separate, unapproved diagnostic review."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from inspect_continuous_ball_changes import OUT, ROOT, tracks
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

VIDEO = ROOT / 'data/samples/france-v-usa-unseen-109m48s-20s.mp4'
DEST = ROOT / 'data/annotations/ball-continuous-france-hard-33-v1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    results = json.loads((OUT / 'comparison.json').read_text())['results']
    old = tracks(results['baseline']['job'])
    new = tracks(results['candidate-continuation-040']['job'])
    selected = sorted(set(old) ^ set(new))
    assert len(selected) == 33
    cap = cv2.VideoCapture(str(VIDEO))
    panels = []
    images = []
    context = OUT / 'hard-review-context'
    context.mkdir(exist_ok=True)
    if args.publish:
        if DEST.exists():
            raise ValueError('Existing review batches must never be overwritten')
        (DEST / 'images').mkdir(parents=True)
    for n in selected:
        b = new.get(n, old.get(n))['bbox']
        cx = round((b['x1'] + b['x2']) / 2)
        cy = round((b['y1'] + b['y2']) / 2)
        x = max(0, min(1280 - 160, cx - 80))
        y = max(0, min(720 - 120, cy - 60))
        strip = []
        for t in [max(0, n-3), n, min(299, n+3)]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, frame = cap.read()
            assert ok
            crop = cv2.resize(frame[y:y+120, x:x+160], (320, 240))
            panel = np.zeros((270, 320, 3), np.uint8)
            panel[30:] = crop
            cv2.putText(panel, f'frame {t} | crop {x},{y}', (4, 20), 0, .5, (255,255,255), 1)
            strip.append(panel)
            if args.publish and t == n:
                cv2.imwrite(str(DEST / 'images' / f'frame-{n:06d}.png'), frame)
        panels.append(np.hstack(strip))
        images.append({'id': n+1, 'file_name': f'frame-{n:06d}.png', 'width':1280,
                       'height':720, 'source_frame_index':n, 'source_timestamp_seconds':n/30,
                       'ball_visibility':'unreviewed'})
    cap.release()
    for start in range(0, len(panels), 6):
        cv2.imwrite(str(context / f'context-{start//6+1}.jpg'), np.vstack(panels[start:start+6]))
    if not args.publish:
        print(context)
        return
    annotations = {'info': {'description':'33 tracker disagreement frames: diagnostic, not an independent test',
        'annotation_status':'unreviewed', 'annotation_task':'ball',
        'source_video':str(VIDEO), 'source_sha256':sha256_file(VIDEO),
        'source_match_id':'france-v-united-states-2019-wwc',
        'parent_source_sha256':'c93ce8318ce9c12d59595f06ccadce8f321210dc56beb8c4cb4888b16f16f273',
        'parent_source_relation':'derived_clip', 'training_admitted':False},
        'images':images, 'annotations':[], 'categories':[{'id':1,'name':'ball'}], 'licenses':[]}
    _write_json_atomic(DEST / 'annotations.coco.json', annotations)
    # Only filled after direct inspection of source-pixel temporal context.
    decisions = json.loads((context / 'visual-decisions.json').read_text())
    drafts = {}
    for n in selected:
        choice = decisions.get(str(n))
        if not choice:
            continue
        b = new.get(n, old.get(n))['bbox']
        visibility = choice if isinstance(choice, str) else choice['visibility']
        bbox = [b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
        if isinstance(choice, dict):
            bbox = choice['bbox']
        drafts[str(n+1)] = {'visibility':visibility, 'bbox':bbox,
            'source_annotation_id':None,
            'reason':'assistant_temporally_supported_visual_verification_of_tracker_box_verify_bounds_and_visibility'}
    _write_json_atomic(DEST / 'review-drafts.json', {'schema_version':'1.0','annotation_task':'ball',
        'source_annotations_sha256':sha256_file(DEST / 'annotations.coco.json'),
        'author':'assistant_visual_review', 'human_approved':False,
        'method':'Tracker proposals visually checked in unboxed source crops at frame -3, current, +3; uncertain frames left undecided.',
        'drafts':drafts})
    session = BallAnnotationReviewStore(DEST).session_payload()
    assert len(session['items']) == 33 and session['progress']['reviewed'] == 0
    print(json.dumps({'batch':str(DEST),'frames':33,'drafts':len(drafts),'progress':session['progress']}))


if __name__ == '__main__':
    main()
