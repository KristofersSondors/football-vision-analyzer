"""Apply the predeclared stages to a new match without annotations."""
import sys,json
import numpy as np
import cv2
from infer_v29 import M,D,sha,CLIPS,N
sys.path.insert(0,str(D/'code'))
import crops_v22 as crops
import flow_v28 as flow
import read_v22 as read
import join_v22 as join
import bridge_v23 as bridge
import temporary_v25 as temp
import motion_v26 as motion
import crossings_v27 as cross
import check_v27 as check
import score_flow_v28 as jump
cv2.setNumThreads(2)
crops.REF=D/'crossing-repair-v16'
crops.BASE=flow.BASE=D
read.CACHE=crops.CACHE=D.parent/'native-132877-v29'
read.CLIPS=crops.CLIPS=CLIPS
join.OUT=read.OUT=crops.OUT=D/'jersey-v22'
raw=crops.reference(M)

def save(folder,key,x):
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/f'{M}-{key}-pred.npy'
    assert np.array_equal(raw[:,:6],x[:,:6])
    assert len(set(zip(x[:,0],x[:,6])))==len(x)
    np.save(file,x)
    (folder/'selected-baseline.json').write_text(json.dumps({'clips':{M:{'sha256':sha(file)}}}))
    print(key,len(x),int((raw[:,6]!=x[:,6]).sum()),flush=True)
    return folder

if not (crops.CACHE/f'{M}.npz').exists(): crops.extract(M)
if not (read.OUT/f'{M}-reads.npz').exists(): read.recognize()
if not (read.OUT/f'{M}-appearance.npz').exists(): read.appearance()
bridge.BASE=save(D/'short','short',join.generate(M)['short'][0])
if 'crops' in sys.argv: sys.exit()
for folder in ('observed-gap-20261216','recovery-evidence-v1'):
    (D/folder).mkdir(exist_ok=True)
np.save(D/'observed-gap-20261216'/f'{M}-combined-pred.npy',raw)
np.save(D/'recovery-evidence-v1'/f'{M}-features.npy',np.load(crops.REF/f'{M}-refined.npz')['colors'])
for mod in (bridge,temp,motion,cross,check):
    mod.ROOT=D
    mod.OUT=D/'repairs'
    mod.OUT.mkdir(exist_ok=True)
temp.BASE=save(D/'clean','clean',bridge.generate(M)['clean'][0])
motion.BASE=save(D/'paired','paired',temp.generate(M)['paired'][0])
cross.BASE=check.BASE=save(D/'interior','interior',motion.generate(M)['interior'][0])
cross.generate(M)
jump.REF=flow.REF=save(D/'guarded','guarded',check.generate(M)['guarded'][0])
jump.OUT=flow.OUT=D/'repairs'
flow.extract(M)
save(D/'jump','jump',jump.generate(M)['jump'][0])
stages={'direction':crops.REF.name,**{k:k for k in ('short','clean','paired','interior','guarded','jump')}}
(D/'predictions.json').write_text(json.dumps({k:{'folder':v,'sha256':sha(D/v/f'{M}-{k}-pred.npy')} for k,v in stages.items()},indent=2))
