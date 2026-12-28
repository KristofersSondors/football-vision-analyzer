"""Fork correction batch, preserving human reviews and adding unverified AI drafts."""
import copy
import json
import shutil
from pathlib import Path

from football_vision.pipeline import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'data/annotations/soccertrack-ball-boot-correction-v1'
TARGET = ROOT/'data/annotations/soccertrack-ball-boot-assisted-v1'
INSPECTION = ROOT/'outputs/tmp/ball-boot-draft-inspection'
# Explicit decisions after inspecting all seven candidate contact sheets.
# Withholding is not an assertion of absence; no negative labels are generated.
WITHHELD = {100,101,102,111,135,136,142,164,166,167,169,170,171,184,203} | set(range(224,250))


def main():
    original = BallAnnotationReviewStore(SOURCE)
    with original._transaction():
        state = copy.deepcopy(original._state)
        original_hash = sha256_file(original.state_path)
        proposals = json.loads((INSPECTION/'proposed-boxes.json').read_text())
        TARGET.mkdir(parents=True,exist_ok=False)
        shutil.copytree(SOURCE/'images',TARGET/'images')
        for name in ('annotations.coco.json','batch-manifest.json'):
            shutil.copy2(SOURCE/name,TARGET/name)
        drafts = {}
        for proposal in proposals:
            n, image_id = proposal['frame'], str(proposal['image_id'])
            if not proposal['bbox'] or n in WITHHELD or image_id in state['reviews']:
                continue
            drafts[image_id] = {
                'visibility':'visible_blurred' if n < 180 else 'visible_clear',
                'bbox':proposal['bbox'], 'source_annotation_id':None,
                'reason':'assistant_temporally_supported_visual_draft_requires_human_box_and_visibility_check',
            }
        payload = {
            'schema_version':'1.0','annotation_task':'ball',
            'source_annotations_sha256':sha256_file(TARGET/'annotations.coco.json'),
            'author':'assistant_visual_review','human_approved':False,
            'method':'Visual temporal anchors, interpolation for search only, local bright-component snapping, then inspection of all 170 crops; ambiguous proposals withheld.',
            'proposal_file_sha256':sha256_file(INSPECTION/'proposed-boxes.json'),
            'drafts':drafts,
        }
        _write_json_atomic(TARGET/'review-drafts.json',payload)
        state['machine_drafts_sha256'] = sha256_file(TARGET/'review-drafts.json')
        state['assistant_fork_provenance'] = {'parent':str(SOURCE),'parent_state_sha256':original_hash,'human_reviews_preserved':True}
        _write_json_atomic(TARGET/'review-state.json',state)
        store = BallAnnotationReviewStore(TARGET)
        result = store.session_payload()
        assert sha256_file(original.state_path) == original_hash
        assert store._state['reviews'] == original._state['reviews']
        _write_json_atomic(TARGET/'assistant-pass-report.json',{
            'draft_count':len(drafts),'preserved_human_reviews':len(state['reviews']),
            'undecided_without_draft':170-len(drafts)-len(state['reviews']),
            'training_exported':False,'parent_state_sha256':original_hash,
            'withheld_after_visual_inspection':sorted(WITHHELD),
            'notice':'Check all draft boxes and visibility states. Blank does not mean absent.',
        })
        print(json.dumps({'drafts':len(drafts),'progress':result['progress']}))


if __name__ == '__main__':
    main()
