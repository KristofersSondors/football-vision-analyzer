"""Freeze the verified night contact batch for a future combined training round."""
import json
from pathlib import Path
from football_vision.training.integrity import _verify_review_export,sha256_file
from football_vision.training.dataset import validate_coco_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]

def main():
    batch=ROOT/'data/annotations/ball-night-contact-16-v1'
    labels=batch/'annotations.reviewed.coco.json'
    _verify_review_export(labels)
    counts=validate_coco_file(labels,task='ball',require_reviewed=True)
    data=json.loads(labels.read_text());info=data['info']
    registry_path=ROOT/'data/annotations/reviewed-fresh-200-round-v1/training-splits.json'
    registry=json.loads(registry_path.read_text())
    for split in ('valid','test'):
        assert info['source_match_id'] not in json.dumps(registry['splits'][split])
        assert info['source_sha256'] not in json.dumps(registry['splits'][split])
    records=[r for r in registry['splits']['train']['batches'] if r['source_match_id']==info['source_match_id']]
    assert records
    old_times=[]
    for r in records:
        old=json.loads((ROOT/r['batch_dir']/'annotations.reviewed.coco.json').read_text())
        old_times.extend(i['source_timestamp_seconds'] for i in old['images'])
    gap=min(abs(i['source_timestamp_seconds']-t) for i in data['images'] for t in old_times)
    assert gap>1, 'Overlapping training frames'
    out=ROOT/'data/annotations/night-contact-round-v1'
    out.mkdir(exist_ok=False)
    _write_json_atomic(out/'staged-batch.json',{'status':'verified_staged_not_trained',
        'batch_dir':batch.relative_to(ROOT).as_posix(),'counts':counts,
        'labels_sha256':sha256_file(labels),'review_state_sha256':sha256_file(batch/'review-state.json'),
        'parent_registry_sha256':sha256_file(registry_path),'source_match_id':info['source_match_id'],
        'minimum_existing_training_gap_seconds':gap,'evaluation_splits_unchanged':True,
        'training_started':False,'reason':'Only two short correlated sequences; combine with separate verified distractor examples before fine-tuning.',
        'negative_policy':'The four occluded frames mean no visible ball box, not proof the ball is outside the camera.',
        'diagnostic_exclusion':'Do not train on ball-continuous-france-hard-33-v1 if reused for regression evaluation.'})
    print((out/'staged-batch.json').read_text())

if __name__=='__main__':main()
