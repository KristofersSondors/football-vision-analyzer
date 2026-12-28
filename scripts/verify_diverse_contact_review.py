"""Validate the mixed-source review and freeze an admission queue, not training."""
import json
from collections import Counter
from pathlib import Path
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.dataset import validate_coco_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/ball-diverse-contact-17-v1'
OUT = ROOT / 'outputs/contact-discovery-20260926/review-verification.json'

def main(batch=BATCH, out=OUT):
    BATCH = batch.resolve()
    labels = BATCH / 'annotations.reviewed.coco.json'
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task='ball', require_reviewed=True)
    data = json.loads(labels.read_text())
    # Normalize provenance in memory only; never rewrite the reviewed export.
    for im in data['images']:
        im.setdefault('source_sha256', data.get('info', {}).get('source_sha256'))
    registry = json.loads((ROOT / 'data/annotations/keeper-training-round-v1/training-splits.json').read_text())
    train_text = json.dumps(registry['splits']['train'])
    held_text = json.dumps([registry['splits'][s] for s in ('valid', 'test')])
    hashes = {}
    for im in data['images']:
        assert im['source_sha256'] in train_text
        assert im['source_sha256'] not in held_text
        digest = sha256_file(BATCH / 'images' / im['file_name'])
        assert digest not in hashes, 'Duplicate new image bytes'
        hashes[digest] = im['id']
    duplicates, shared_frames = [], []
    for record in registry['splits']['train']['batches']:
        old_batch = ROOT / record['batch_dir']
        old = json.loads((old_batch / 'annotations.reviewed.coco.json').read_text())
        for im in old['images']:
            digest = sha256_file(old_batch / 'images' / im['file_name'])
            if digest in hashes:
                duplicates.append(dict(batch=record['batch_dir'], image_id=hashes[digest]))
            source = im.get('source_sha256', old.get('info', {}).get('source_sha256'))
            for new in data['images']:
                if source == new['source_sha256'] and im.get('source_frame_index') == new['source_frame_index']:
                    shared_frames.append(dict(batch=record['batch_dir'], image_id=new['id'],
                        same_crop=im.get('crop_xywh') == new['crop_xywh']))
    assert not duplicates, 'Existing identical training images'
    assert not any(r['same_crop'] for r in shared_frames), 'Existing same frame/crop'
    report = dict(status='verified_pending_admission', images=counts['images'],
        ball_boxes=counts['annotations'], negative_images=counts['images']-counts['annotations'],
        events=len({im['event_id'] for im in data['images']}),
        matches=len({im['source_sha256'] for im in data['images']}),
        review_sources=dict(Counter(im.get('review_source') for im in data['images'])),
        labels_sha256=sha256_file(labels),review_state_sha256=sha256_file(BATCH/'review-state.json'),
        duplicate_image_bytes=duplicates,existing_same_source_frames=shared_frames,
        training_started=False,production_changed=False,
        admission_requirement='Preserve original review hashes and provenance; partition mixed-source batches before using the single-source materializer.',
        limitations='Byte and explicit source/frame/crop checks only. Derived clips without offsets and temporal near-duplicates are not fully audited. These are existing training matches, not independent test coverage.')
    _write_json_atomic(out,report)
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
