"""Create a small, visually drafted multi-event review; never auto-admit labels."""
import json
from pathlib import Path
import cv2
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / 'outputs/contact-discovery-20260926'
DEST = ROOT / 'data/annotations/ball-diverse-contact-17-v1'
# Boxes are native crop coordinates, manually inspected in neighboring frames.
BOXES = {
    'amateur-3060--0.5': ([183,139,16,16], 'visible_partial', 'keeper-placement'),
    'amateur-3060-+0.0': ([190,153,14,12], 'visible_partial', 'keeper-placement'),
    'amateur-3060-+0.5': ([183,149,17,16], 'visible_clear', 'keeper-release'),
    'amateur-3360--0.5': ([204,155,12,12], 'visible_partial', 'keeper-foot-contact'),
    'amateur-3360-+0.0': ([210,154,13,12], 'visible_clear', 'keeper-ground-ball'),
    'amateur-3360-+0.5': ([209,155,14,13], 'visible_clear', 'keeper-ground-ball'),
    'amateur-3240--0.5': ([190,197,27,24], 'visible_clear', 'foot-contact'),
    'amateur-3240-+0.0': ([194,195,26,25], 'visible_partial', 'contested-foot-contact'),
    'amateur-3240-+0.5': ([134,210,28,26], 'visible_clear', 'contact-release'),
    'france-1200--0.5': ([307,174,14,6], 'visible_blurred', 'tiny-moving-ball'),
    'france-1200-+0.0': ([425,188,11,7], 'visible_blurred', 'tiny-moving-ball'),
    'france-1200-+0.5': ([498,181,8,6], 'visible_clear', 'tiny-foot-contact'),
    'france-960-+0.0': ([107,90,7,6], 'visible_clear', 'stationary-ball'),
}
NEGATIVES = [
    ('france-1200-+0.0', [600,480,80,70], 'penalty-spot'),
    ('amateur-3360-+0.0', [810,400,70,70], 'keeper-gloves'),
    ('amateur-3240-+0.5', [1100,600,100,120], 'boots'),
    ('france-960-+0.0', [275,390,70,100], 'player'),
]

def main():
    if DEST.exists():
        raise ValueError('Refusing to overwrite a review batch')
    sources = json.loads((DISC / 'inventory.json').read_text())
    registry = json.loads((ROOT / 'data/annotations/keeper-training-round-v1/training-splits.json').read_text())
    for source in sources.values():
        source['sha256'] = sha256_file(Path(source['source']))
        assert source['sha256'] in json.dumps(registry['splits']['train'])
        assert all(source['sha256'] not in json.dumps(registry['splits'][s]) for s in ('valid','test'))
    events = {e['stem']: e for e in json.loads((DISC / 'events.json').read_text())}
    examples = [(stem, None, box, vis, tag) for stem,(box,vis,tag) in BOXES.items()]
    examples += [(stem,crop,None,'out_of_frame',tag) for stem,crop,tag in NEGATIVES]
    (DEST / 'images').mkdir(parents=True)
    images, drafts, ledger = [], {}, []
    for i,(stem,custom,box,vis,tag) in enumerate(examples,1):
        event = events[stem]
        source = sources[event['source']]
        crop = list(custom or event['crop'])
        if event['event_id'] == 'amateur-3360' and not custom:
            crop[2] = 400  # Exclude the separate sideline ball at the right edge.
        x,y,w,h = crop
        native = DISC / f'{stem}-native.png'
        im = cv2.imread(str(native))
        assert im is not None
        name = f'{i:02d}-{stem}.png'
        assert cv2.imwrite(str(DEST / 'images' / name), im[y:y+h,x:x+w])
        if box:
            assert 0 <= box[0] < box[0]+box[2] <= w
            assert 0 <= box[1] < box[1]+box[3] <= h
        provenance = dict(source_video=source['source'], source_sha256=source['sha256'],
            parent_source_video=source['source'],parent_source_sha256=source['sha256'],
            source_frame_index=event['frame'],source_timestamp_seconds=event['time'],
            parent_source_frame_index=event['frame'],parent_source_timestamp_seconds=event['time'],
            event_id=event['event_id'],crop_xywh=crop,parent_image_sha256=sha256_file(native),
            scenario=tag,intended_split='train')
        images.append(dict(id=i,file_name=name,width=w,height=h,ball_visibility='unreviewed',**provenance))
        drafts[str(i)] = dict(visibility=vis,bbox=box,source_annotation_id=None,
            reason=('Visually drafted from native pixels and neighboring frames; verify boundary.' if box else
                    'No ball INSIDE THIS CROP; the active ball is elsewhere in the full source frame.'))
        ledger.append(dict(image_id=i,review_status='unreviewed',training_admitted=False,**provenance))
    base = DEST / 'annotations.coco.json'
    _write_json_atomic(base,dict(info=dict(annotation_task='ball',annotation_status='unreviewed',
        description='13 positive and 4 negative crops from five events in two existing training matches',
        source_layout='per_image',training_admitted=False,intended_split='train',
        limitations='Assistant drafts, not ground truth. Events correlated within match. Not a new-match test. Preserve per-image source metadata at admission.'),
        images=images,annotations=[],categories=[dict(id=1,name='ball')],licenses=[]))
    _write_json_atomic(DEST / 'review-drafts.json',dict(schema_version='1.0',annotation_task='ball',
        source_annotations_sha256=sha256_file(base),author='assistant_visual_review',human_approved=False,
        method='Manual native-pixel visual inspection with neighboring frames; no interpolated labels.',drafts=drafts))
    _write_json_atomic(DEST / 'event-ledger.json',dict(examples=ledger,training_admitted=False))
    progress = BallAnnotationReviewStore(DEST).session_payload()['progress']
    assert progress['total'] == 17 and progress['reviewed'] == 0
    print(progress)

if __name__ == '__main__':
    main()
