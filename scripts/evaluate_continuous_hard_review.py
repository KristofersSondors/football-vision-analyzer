"""Score cached tracks on human-reviewed disagreement frames, not a full test set."""
import json
from collections import Counter

from inspect_continuous_ball_changes import OUT, tracks
from prepare_continuous_hard_review import DEST
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right = min(a[0]+a[2], b[0]+b[2])
    bottom = min(a[1]+a[3], b[1]+b[3])
    intersection = max(0, right-left)*max(0, bottom-top)
    union = a[2]*a[3]+b[2]*b[3]-intersection
    return intersection/union if union else 0.0


def main():
    store = BallAnnotationReviewStore(DEST)
    session = store.session_payload()
    if not session['progress']['can_finalize']:
        raise ValueError(f"Review not complete: {session['progress']}")
    # Export through the review store so its integrity and geometry checks run.
    store.finalize()
    reviewed = DEST/'annotations.reviewed.coco.json'
    data = json.loads(reviewed.read_text())
    truth = {a['image_id']: a['bbox'] for a in data['annotations']}
    jobs = json.loads((OUT/'comparison.json').read_text())['results']
    report = {'reviewed_frames':len(data['images']), 'visible_balls':len(truth),
              'reviewed_annotations_sha256':sha256_file(reviewed),
              'visibility':dict(Counter(im['ball_visibility'] for im in data['images'])),
              'review_sources':dict(Counter(im['review_source'] for im in data['images'])),
              'iou_threshold':0.5, 'results':{}, 'production_changed':False,
              'training_admitted':False,
              'limitations':['Selected tracker-disagreement frames, not the full 300-frame clip.',
                  'France source match was used in training; not a generalization test.',
                  'Most labels were accepted tracker-derived drafts; not a blind independent evaluation.',
                  'A low-IoU box is a localization failure, not necessarily a wrong-object lock.']}
    for name, job in jobs.items():
        predictions = tracks(job['job'])
        counts = Counter(tp=0, fp=0, fn=0, tracks_present=0, localization_failures=0)
        rows = []
        for im in data['images']:
            frame = im['source_frame_index']
            pred = predictions.get(frame)
            box = truth.get(im['id'])
            overlap = None
            if pred:
                counts['tracks_present'] += 1
                b = pred['bbox']
                predicted = [b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
                overlap = iou(predicted, box) if box else 0
                if box and overlap >= 0.5:
                    counts['tp'] += 1
                else:
                    counts['fp'] += 1
                    if box:
                        counts['fn'] += 1
                        counts['localization_failures'] += 1
            elif box:
                counts['fn'] += 1
            rows.append({'frame':frame, 'visible':box is not None, 'track_present':pred is not None,
                         'iou':overlap})
        report['results'][name] = {**counts, 'frames':rows}
    _write_json_atomic(OUT/'human-reviewed-comparison.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'results'}, indent=2))
    for name, result in report['results'].items():
        print(name, json.dumps({k:v for k,v in result.items() if k!='frames'}))


if __name__ == '__main__':
    main()
