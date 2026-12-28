import copy
import json
import pytest
from football_vision.training.integrity import _verify_review_export, sha256_file

def fixture(tmp_path):
    parent=tmp_path/'parent';child=tmp_path/'child'
    for path in (parent,child):(path/'images').mkdir(parents=True)
    original=dict(info={},images=[dict(id=1,file_name='one.png',source_sha256='a'*64)],
                  annotations=[dict(id=1,image_id=1,bbox=[1,2,3,4])],categories=[dict(id=1,name='ball')])
    p=parent/'annotations.reviewed.coco.json';p.write_text(json.dumps(original))
    (parent/'review-state.json').write_text('{}')
    for path in (parent,child):(path/'images/one.png').write_bytes(b'image')
    subset=copy.deepcopy(original)
    subset['info']=dict(source_sha256='a'*64,review_partition=dict(labels_path=str(p),
        labels_sha256=sha256_file(p),state_sha256=sha256_file(parent/'review-state.json')))
    c=child/'annotations.reviewed.coco.json';c.write_text(json.dumps(subset))
    return p,c,subset

def test_exact_partition_passes(tmp_path):
    _,c,_=fixture(tmp_path)
    _verify_review_export(c)

@pytest.mark.parametrize('change',['box','image','parent_state','source','omit'])
def test_changed_partition_rejected(tmp_path,change):
    p,c,data=fixture(tmp_path)
    if change=='box':data['annotations'][0]['bbox'][0]=99
    if change=='source':data['info']['source_sha256']='b'*64
    if change=='omit':data['images']=[]
    if change=='image':(c.parent/'images/one.png').write_bytes(b'changed')
    if change=='parent_state':(p.parent/'review-state.json').write_text('{"changed":true}')
    c.write_text(json.dumps(data))
    with pytest.raises(ValueError):_verify_review_export(c)
