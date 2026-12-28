"""Freeze verified keeper crops with the existing mixed training set."""
import json
from pathlib import Path
from football_vision.training.integrity import _verify_review_export,sha256_file
from football_vision.training.dataset import validate_coco_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/annotations/keeper-training-round-v1'
DATASET=ROOT/'data/processed/football-ball-keeper-v1'
BATCH=ROOT/'data/annotations/ball-amateur-keeper-crops-12-v1'

def main():
    if OUT.exists() or DATASET.exists():raise ValueError('Never overwrite a frozen round')
    labels=BATCH/'annotations.reviewed.coco.json'
    _verify_review_export(labels)
    counts=validate_coco_file(labels,task='ball',require_reviewed=True)
    data=json.loads(labels.read_text());info=data['info'];label_hash=sha256_file(labels)
    registry=json.loads((ROOT/'data/annotations/contact-training-round-v1/training-splits.json').read_text())
    held=json.dumps([registry['splits'][s] for s in ('valid','test')],sort_keys=True)
    assert info['source_match_id'] not in held and info['parent_source_sha256'] not in held
    reserved=ROOT/'data/annotations/ball-keeper-hands-diagnostic-8-v1/annotations.reviewed.coco.json'
    reserved_hash=sha256_file(reserved)
    hashes={sha256_file(BATCH/'images'/im['file_name']):im['file_name'] for im in data['images']}
    assert len(hashes)==len(data['images']), 'Duplicate new image bytes'
    same_frame=[]
    for record in registry['splits']['train']['batches']:
        old_batch=ROOT/record['batch_dir']
        old=json.loads((old_batch/'annotations.reviewed.coco.json').read_text())
        for im in old['images']:
            assert sha256_file(old_batch/'images'/im['file_name']) not in hashes, 'Existing identical image bytes'
            # A shared frame is allowed for a distinct crop but reported, not independent data.
            if old.get('info',{}).get('source_sha256')==info['source_sha256']:
                for new in data['images']:
                    if im.get('source_frame_index')==new['source_frame_index']:
                        assert im.get('crop_xywh')!=new['crop_xywh'], 'Existing same frame and crop'
                        same_frame.append({'batch':record['batch_dir'],'frame':new['source_frame_index']})
    record={'batch_dir':BATCH.relative_to(ROOT).as_posix(),
        **{k:info[k] for k in ('source_sha256','parent_source_sha256','source_match_id')},
        'images':counts['images'],'review_status':'reviewed','reviewed_annotations':counts['annotations'],
        'reviewed_negatives':counts['images']-counts['annotations']}
    registry['splits']['train']['batches'].append(record)
    assert 'ball-keeper-hands-diagnostic-8-v1' not in json.dumps(registry)
    assert held==json.dumps([registry['splits'][s] for s in ('valid','test')],sort_keys=True)
    OUT.mkdir();_write_json_atomic(OUT/'training-splits.json',registry)
    manifest=materialize_reviewed_ball_dataset(OUT/'training-splits.json',DATASET,
        project_root=ROOT,splits=('train','valid'))
    assert sha256_file(labels)==label_hash and sha256_file(reserved)==reserved_hash
    report={'status':'dataset_ready_not_trained','new_images':counts['images'],
        'new_ball_boxes':counts['annotations'],'new_negatives':counts['images']-counts['annotations'],
        'labels_sha256':label_hash,'reserved_keeper_diagnostic_sha256':reserved_hash,
        'duplicate_image_bytes':0,'same_source_frame_different_crop':same_frame,
        'training_started':False,'production_changed':False,'test_materialized':False,
        'splits':{s:{k:manifest['splits'][s][k] for k in ('images','annotations','negative_images')}
                  for s in manifest['materialized_splits']},
        'sampling_policy':'No extra oversampling. One correlated keeper sequence, replay mixed existing data.',
        'limitations':'Encoded-byte and explicit source-frame/crop duplicate audit; near-duplicates and derived clips with missing offset metadata may remain. No claim of new independent match coverage.'}
    _write_json_atomic(OUT/'preparation-report.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
