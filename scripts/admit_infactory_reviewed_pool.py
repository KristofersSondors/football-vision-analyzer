"""Register the completed Infactory review in the noncommercial research pool."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/infactory-research-review-v1/b0558318-visual-review-v2'
POOL = ROOT / 'data/annotations/infactory-research-pool-v1/pool.json'
REPORT = ROOT / 'outputs/infactory-research-review-v1/approved-160-admission.json'


def main():
    session = BallAnnotationReviewStore(BATCH).session_payload()
    if not session['progress']['can_finalize']:
        raise ValueError('Human review is incomplete')
    labels = BATCH / 'annotations.reviewed.coco.json'
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task='ball', require_reviewed=True)
    data = json.loads(labels.read_text(encoding='utf-8'))
    info = data['info']
    if not info['noncommercial_research_only'] or info['declared_license'] != 'CC BY-NC 4.0':
        raise ValueError('Unexpected source rights metadata')
    if counts['images'] != 160:
        raise ValueError('Unexpected source frame count')
    files = []
    for im in data['images']:
        path = BATCH / 'images' / im['file_name']
        pixels = cv2.imread(str(path))
        if pixels is None or pixels.shape[:2] != (im['height'], im['width']):
            raise ValueError(f"Invalid image {im['file_name']}")
        files.append({'image_id': im['id'], 'file_name': im['file_name'], 'sha256': sha256_file(path)})
    record = {
        'batch_dir': BATCH.relative_to(ROOT).as_posix(),
        'reviewed_labels_sha256': sha256_file(labels),
        'review_state_sha256': sha256_file(BATCH / 'review-state.json'),
        'source_sha256': info['source_sha256'],
        'source_match_id': info['source_match_id'],
        'source_dataset': info['source_dataset'],
        'source_revision': info['source_revision'],
        'license': info['declared_license'],
        'approved_images': counts['images'],
        'approved_ball_boxes': counts['annotations'],
        'approved_negative_images': counts['images'] - counts['annotations'],
        'visibility_counts': dict(Counter(im['ball_visibility'] for im in data['images'])),
        'training_admitted': True,
        'permitted_use': 'noncommercial_research_training',
        'images': files,
    }
    pool = {
        'schema_version': '1.0', 'annotation_task': 'ball',
        'status': 'human_reviewed_research_training_pool',
        'noncommercial_research_only': True,
        'commercial_product_training_admitted': False,
        'batches': [record],
        'held_out_source_ids': ['2e3b6c35-72de-4135-8fab-d55ff4a6eb23'],
        'split_note': 'Source IDs are anonymized. Match-level independence from the separate clip remains unverified.',
    }
    if POOL.exists():
        old = json.loads(POOL.read_text(encoding='utf-8'))
        if old != pool:
            raise ValueError('Existing pool changed; create a new version instead of overwriting it')
    else:
        _write_json_atomic(POOL, pool)
    report = {
        'status': 'approved_batch_admitted_to_research_pool',
        'completed_at': datetime.now(timezone.utc).isoformat(),
        'pool': str(POOL), 'images': counts['images'],
        'ball_boxes': counts['annotations'], 'negative_images': counts['images']-counts['annotations'],
        'visibility_counts': record['visibility_counts'],
        'all_images_decoded_and_hashed': True,
        'review_export_matches_saved_corrections': True,
        'training_started': False,
        'default_model_changed': False,
    }
    _write_json_atomic(REPORT, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
