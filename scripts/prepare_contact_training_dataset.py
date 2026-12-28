"""Combine verified contact frames and contrast crops without changing held-out data."""
import json
from pathlib import Path
from football_vision.training.integrity import _verify_review_export,sha256_file
from football_vision.training.dataset import validate_coco_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
def main():
    out=ROOT/'data/annotations/contact-training-round-v1'
    dataset=ROOT/'data/processed/football-ball-contact-v1'
    if out.exists() or dataset.exists():raise ValueError('Never overwrite a frozen dataset')
    registry=json.loads((ROOT/'data/annotations/reviewed-fresh-200-round-v1/training-splits.json').read_text())
    held=json.dumps([registry['splits'][s] for s in ('valid','test')],sort_keys=True)
    records=[]
    for name in ('ball-night-contact-16-v1','ball-night-contact-contrast-12-v1'):
        batch=ROOT/'data/annotations'/name;path=batch/'annotations.reviewed.coco.json'
        _verify_review_export(path);counts=validate_coco_file(path,task='ball',require_reviewed=True)
        data=json.loads(path.read_text());info=data['info']
        assert info['source_match_id'] not in held and info['parent_source_sha256'] not in held
        assert any(r['source_match_id']==info['source_match_id'] for r in registry['splits']['train']['batches'])
        record={'batch_dir':batch.relative_to(ROOT).as_posix(),
            **{k:info[k] for k in ('source_sha256','parent_source_sha256','source_match_id')},
            'images':counts['images'],'review_status':'reviewed','reviewed_annotations':counts['annotations'],
            'reviewed_negatives':counts['images']-counts['annotations']}
        registry['splits']['train']['batches'].append(record)
        records.append({**record,'labels_sha256':sha256_file(path)})
    assert held==json.dumps([registry['splits'][s] for s in ('valid','test')],sort_keys=True)
    out.mkdir()
    _write_json_atomic(out/'training-splits.json',registry)
    manifest=materialize_reviewed_ball_dataset(out/'training-splits.json',dataset,project_root=ROOT,splits=('train','valid'))
    report={'status':'dataset_ready_not_trained','new_samples':28,'new_ball_boxes':16,
        'new_negative_images':12,'batches':records,'training_started':False,'production_changed':False,
        'evaluation_unchanged':True,'test_materialized':False,
        'limitations':'Two short night sequences plus derived crops, not 28 independent moments or new matches. Crop negatives refer only to crop content.',
        'splits':{s:{k:manifest['splits'][s][k] for k in ('images','annotations','negative_images')} for s in manifest['materialized_splits']}}
    _write_json_atomic(out/'preparation-report.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
