"""Freeze the reviewed Infactory supplement in a separate research experiment."""
import copy
import json
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
NAME = 'infactory-reviewed-160-v1'
ROUND = ROOT / 'data/annotations' / NAME
DATASET = ROOT / 'data/processed' / ('football-ball-' + NAME)
CONFIG = ROOT / 'configs/training' / ('rfdetr-small-' + NAME + '.json')
POOL = ROOT / 'data/annotations/infactory-research-pool-v1/pool.json'
BASE = ROOT / 'configs/training/rfdetr-small-hf-clip-group-v1.json'


def main():
    if any(path.exists() for path in (ROUND, DATASET, CONFIG)):
        raise FileExistsError('Never overwrite an existing frozen experiment')
    config = json.loads(BASE.read_text())
    base_registry = ROOT / config['split_registry']
    registry = json.loads(base_registry.read_text())
    held_out = copy.deepcopy({k: registry['splits'][k] for k in ('valid', 'test')})
    pool = json.loads(POOL.read_text())
    if not pool['noncommercial_research_only']:
        raise ValueError('Unexpected pool use policy')
    existing = json.dumps(registry['splits'])
    new_hashes = set()
    records = []
    for record in pool['batches']:
        batch = ROOT / record['batch_dir']
        labels = batch / 'annotations.reviewed.coco.json'
        if (sha256_file(labels) != record['reviewed_labels_sha256'] or
                sha256_file(batch / 'review-state.json') != record['review_state_sha256']):
            raise ValueError('Approved review changed after pool admission')
        if record['source_sha256'] in existing or record['source_match_id'] in existing:
            raise ValueError('New source already occurs in the base registry')
        _verify_review_export(labels)
        counts = validate_coco_file(labels, task='ball', require_reviewed=True)
        for image in record['images']:
            digest = sha256_file(batch / 'images' / image['file_name'])
            if digest != image['sha256'] or digest in new_hashes:
                raise ValueError('Changed or duplicate research image')
            new_hashes.add(digest)
        info = json.loads(labels.read_text())['info']
        entry = {key: record[key] for key in ('batch_dir', 'source_sha256', 'source_match_id')}
        entry.update(parent_source_sha256=info['parent_source_sha256'],
                     images=counts['images'], review_status='reviewed',
                     reviewed_annotations=counts['annotations'],
                     reviewed_negatives=counts['images'] - counts['annotations'])
        registry['splits']['train']['batches'].append(entry)
        records.append(entry)
    base_manifest = json.loads((ROOT / config['dataset_dir'] / 'dataset-manifest.json').read_text())
    # Hash comparison catches repeated pixels even if the source identifiers differ.
    for split in base_manifest['splits'].values():
        for image in split['files']:
            if image['sha256'] in new_hashes:
                raise ValueError('Research image duplicates existing frozen data')
    assert held_out == {k: registry['splits'][k] for k in ('valid', 'test')}
    registry['noncommercial_research_only'] = True
    registry['research_pool_sha256'] = sha256_file(POOL)
    registry_path = ROUND / 'training-splits.json'
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(registry_path, DATASET, project_root=ROOT, splits=('train', 'valid'))
    verification = verify_frozen_dataset(DATASET, registry_path=registry_path, project_root=ROOT, task='ball')
    assert manifest['splits']['train']['images'] == 2383
    assert manifest['splits']['valid']['output_annotations_sha256'] == base_manifest['splits']['valid']['output_annotations_sha256']
    checkpoint = ROOT / 'models/checkpoints/rfdetr-small-hf-clip-group-v1/checkpoint_best_total.pth'
    config.update(dataset_dir=DATASET.relative_to(ROOT).as_posix(),
                  split_registry=registry_path.relative_to(ROOT).as_posix(),
                  output_dir='models/checkpoints/rfdetr-small-' + NAME,
                  initial_checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                  initial_checkpoint_sha256=sha256_file(checkpoint), epochs=2, run_test=False)
    config['experiment'] = {
        'name': NAME,
        'hypothesis': 'New human-corrected visible, partial, blurred and absent-ball frames improve ball detection on fixed development validation.',
        'data_policy': '160 reviewed frames added to existing 2223 train images; noncommercial research only. Consecutive replay frames are correlated. Anonymized clip identities do not prove match independence.',
        'evaluation_policy': 'Keep Chelsea 140-image validation unchanged; compare candidate against the starting checkpoint. Watford test stays locked. Infactory 588-frame holdout is pending review. No automatic default promotion.',
        'budget': 'Two local RTX 4060 CUDA epochs, batch size 1 with 8 accumulation steps at 896 pixels.',
        'noncommercial_research_only': True,
    }
    _write_json_atomic(CONFIG, config)
    report = {
        'status': 'ready_for_research_training', 'config': str(CONFIG),
        'added_batches': records, 'verification': verification,
        'splits': {k: {field: manifest['splits'][k][field] for field in ('images', 'annotations', 'negative_images')} for k in ('train', 'valid')},
        'held_out_unchanged': True, 'pool_sha256': sha256_file(POOL),
    }
    _write_json_atomic(ROUND / 'preparation-report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
