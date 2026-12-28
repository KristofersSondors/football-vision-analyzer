"""Integrate verified labels without rewriting reviews or changing evaluation splits."""
import copy
import json
import shutil
from pathlib import Path
from football_vision.training.integrity import _verify_review_export, sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.dataset import validate_coco_file
from football_vision.training.review import _write_json_atomic
from scripts.verify_diverse_contact_review import main as verify_review

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/annotations/keeper-training-round-v2'
DATASET=ROOT/'data/processed/football-ball-keeper-v2'
MIXED=ROOT/'data/annotations/ball-diverse-contact-17-v1'
KEEPER=ROOT/'data/annotations/ball-keeper-events-9-v2'

def main():
    if OUT.exists() or DATASET.exists():raise ValueError('Never overwrite frozen data')
    verify_review(MIXED,ROOT/'outputs/contact-discovery-20260926/review-verification.json')
    verify_review(KEEPER,ROOT/'outputs/keeper-round2-discovery/review-verification.json')
    registry=json.loads((ROOT/'data/annotations/keeper-training-round-v1/training-splits.json').read_text())
    held=copy.deepcopy({s:registry['splits'][s] for s in ('valid','test')})
    originals={str(p):sha256_file(p) for p in [MIXED/'annotations.reviewed.coco.json',KEEPER/'annotations.reviewed.coco.json']}
    reserved=ROOT/'data/annotations/ball-keeper-hands-diagnostic-8-v1/annotations.reviewed.coco.json'
    reserved_hash=sha256_file(reserved)
    parent=MIXED/'annotations.reviewed.coco.json';data=json.loads(parent.read_text())
    OUT.mkdir()
    batches=[]
    for source in sorted({im['source_sha256'] for im in data['images']}):
        dest=OUT/f'partition-{source[:12]}';(dest/'images').mkdir(parents=True)
        subset=copy.deepcopy(data)
        subset['images']=[im for im in data['images'] if im['source_sha256']==source]
        ids={im['id'] for im in subset['images']}
        subset['annotations']=[a for a in data['annotations'] if a['image_id'] in ids]
        match=next(r['source_match_id'] for r in registry['splits']['train']['batches'] if r.get('source_sha256')==source)
        subset['info'].update(source_sha256=source,parent_source_sha256=source,source_match_id=match,
            review_partition=dict(labels_path=str(parent),labels_sha256=sha256_file(parent),state_sha256=sha256_file(MIXED/'review-state.json')))
        for im in subset['images']:shutil.copy2(MIXED/'images'/im['file_name'],dest/'images'/im['file_name'])
        _write_json_atomic(dest/'annotations.reviewed.coco.json',subset)
        _verify_review_export(dest/'annotations.reviewed.coco.json')
        batches.append(dest)
    batches.append(KEEPER)
    for batch in batches:
        p=batch/'annotations.reviewed.coco.json';_verify_review_export(p)
        counts=validate_coco_file(p,task='ball',require_reviewed=True)
        info=json.loads(p.read_text())['info']
        registry['splits']['train']['batches'].append(dict(batch_dir=batch.relative_to(ROOT).as_posix(),
            **{k:info[k] for k in ('source_sha256','parent_source_sha256','source_match_id')},
            images=counts['images'],review_status='reviewed',reviewed_annotations=counts['annotations'],
            reviewed_negatives=counts['images']-counts['annotations']))
    assert held=={s:registry['splits'][s] for s in ('valid','test')}
    _write_json_atomic(OUT/'training-splits.json',registry)
    manifest=materialize_reviewed_ball_dataset(OUT/'training-splits.json',DATASET,project_root=ROOT,splits=('train','valid'))
    checks=verify_frozen_dataset(DATASET,registry_path=OUT/'training-splits.json',project_root=ROOT,task='ball')
    assert all(sha256_file(Path(p))==h for p,h in originals.items())
    assert sha256_file(reserved)==reserved_hash
    report=dict(status='dataset_ready_not_trained',new_images=26,new_ball_boxes=22,new_negative_images=4,
        original_review_hashes=originals,reserved_keeper_hash=reserved_hash,training_started=False,production_changed=False,
        test_materialized=False,verification=checks,
        splits={s:{k:manifest['splits'][s][k] for k in ('images','annotations','negative_images')} for s in ('train','valid')},
        limitations='Seven events in two existing training matches, not new-match coverage. Three crops reuse existing source frames; no extra oversampling. Derived-clip temporal overlap not fully audited.')
    _write_json_atomic(OUT/'preparation-report.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
