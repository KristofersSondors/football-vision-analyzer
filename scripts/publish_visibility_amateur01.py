"""Preserve human saves and publish an explicitly bounded visual classification pass."""
import copy
import json
import shutil
from pathlib import Path
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/annotations/review-1000-20260928/amateur-01'
DEST=ROOT/'data/annotations/review-1000-20260928/amateur-01-visual-v2'
INSPECTION=ROOT/'outputs/review-1000-20260928/visibility-amateur-01/inspected-candidates.json'
GROUPS={
 'visible_clear':[15,16,17,18,19,29,30,40,42,53,55,56,59,63,64,70,73,78,83,85,87,91,92,99],
 'visible_blurred':[22,39,50,57,61,65,66,71,75,77,79,80,84,89,93,95,96,98],
 'visible_partial':[23,24,26,41,47,52,67,82,86,88,94],
}
UNCERTAIN={21:'Distant object near/behind goal; active ball identity uncertain',
 34:'Suggestion appears to be a boot',37:'Suggestion appears to be background person/equipment',
 48:'Suggestion is a car wheel',58:'Tiny object near goal; active identity uncertain',
 62:'Suggestion appears to be player legs/boots',69:'Ball identity obscured/uncertain',97:'Object near sideline not confidently identifiable'}
def main():
    if DEST.exists():raise ValueError('Never overwrite saved review')
    original=BallAnnotationReviewStore(SOURCE)
    checked=json.loads(INSPECTION.read_text())['ids']
    decisions={str(i):v for v,ids in GROUPS.items() for i in ids}
    assert set(map(int,decisions)) | set(UNCERTAIN)==set(checked)
    assert len(decisions)+len(UNCERTAIN)==len(checked)
    with original._transaction():
        reviews=copy.deepcopy(original._state['reviews'])
        oldhash=sha256_file(original.state_path) if original.state_path.exists() else None
        old=json.loads((SOURCE/'review-drafts.json').read_text());drafts={}
        DEST.mkdir();shutil.copy2(SOURCE/'annotations.coco.json',DEST/'annotations.coco.json')
        shutil.copytree(SOURCE/'images',DEST/'images')
        for key,visibility in decisions.items():
            if key in reviews:continue
            draft=copy.deepcopy(old['drafts'][key]);draft['visibility']=visibility
            draft['reason']='Visual crop/context inspection: provisional visibility subtype. Verify original detector box before saving.'
            drafts[key]=draft
        _write_json_atomic(DEST/'review-drafts.json',dict(schema_version='1.0',annotation_task='ball',
            source_annotations_sha256=sha256_file(DEST/'annotations.coco.json'),author='assistant_visual_visibility_pass',
            human_approved=False,method=f'Inspected {len(checked)} previously drafted, unsaved candidates using whole-frame thumbnails and 2x nearest-neighbor native-detail crops. No temporal inference of stationary/absent states. Other frames remain undecided.',drafts=drafts))
        store=BallAnnotationReviewStore(DEST);store._state['reviews']=reviews
        store._state['assistant_fork_provenance']=dict(parent=str(SOURCE),parent_state_sha256=oldhash,human_reviews_preserved=len(reviews))
        _write_json_atomic(store.state_path,store._state)
        session=BallAnnotationReviewStore(DEST).session_payload()
        assert BallAnnotationReviewStore(DEST)._state['reviews']==reviews
        assert (sha256_file(original.state_path) if original.state_path.exists() else None)==oldhash
        report=dict(total=100,visually_inspected_candidates=len(checked),new_classified_drafts=len(drafts),
            saved_decisions_preserved=len(reviews),uncertain_candidate_reasons=UNCERTAIN,
            progress=session['progress'],original_unchanged=True,training_admitted=False,
            scope=f'{SOURCE.name} only. Other sets not visually classified in this pass.')
        _write_json_atomic(DEST/'visual-pass-report.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
