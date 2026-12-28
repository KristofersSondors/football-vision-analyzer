"""Adapt only camera-dependent stages, file locations, and variable visible labels."""
import sys
from pathlib import Path
base=Path('outputs/research/holdout-v30')
D=base/('v_ITo3sCnpw_k_c0'+sys.argv[1])
sys.path.insert(0,str(D))
from infer_v30 import N,M
old=base.parent/'holdout-v29'/'code'
code=D/'code'
code.mkdir(exist_ok=True)
for name in ['crops_v22','flow_v28']:
 (code/(name+'.py')).write_text((old/(name+'.py')).read_text().replace('range(5958)',f'range({N})'))
s=(old/'replay.py').read_text().replace('infer_v29','infer_v30')
s=s[:s.index('# Same university')]+s[s.index('arm=sys.argv'):]
s=s.replace('width=4096, height=1084','width=1280, height=720').replace('    field = (','    config=replace(config, field_filter=replace(config.field_filter, normalized_polygon=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))\n    field = (')
s=s[:s.index('    position, ensemble')]+'''    # No static geometry on panning TV footage.
    rows=control.copy()
    rows, _ = panorama_link.bridge(rows, aligned)
'''+s[s.index('    rows, _ = edge_refinement.vacancy'):]
(D/'replay.py').write_text(s)
s=Path('scripts/repair_v29.py').read_text().replace('infer_v29','infer_v30').replace("D.parent/'native-132877-v29'","D.parent.parent/('native-'+M+'-v30')")
(D/'repair.py').write_text(s)
s=Path('scripts/score_v29.py').read_text().replace('infer_v29','infer_v30')
s=s[:s.index('label=D')]+'''label=D/'gt.txt'
b=label.read_bytes()
assert sha(label)==json.loads((D/'plan.json').read_text())['labels_sha256']
data=np.loadtxt(label,delimiter=',')
print(data.shape,data.min(0),data.max(0))
assert data[:,0].min()==1 and data[:,0].max()==N
if data.shape[1]>=7: data=data[data[:,6]>0]
players=sorted(set(map(int,data[:,1])))
gt=np.zeros((N,len(players),4))
truth={t:[] for t in range(N)}
for frame,player,l,t,w,h,*_ in data:
 f=int(frame)-1
 j=players.index(int(player))
 assert w>0 and h>0 and not gt[f,j].any()
 gt[f,j]=[l,t,l+w,t+h]
 truth[f].append((j+1,gt[f,j].tolist()))
for batch in truth.values():batch.sort()
assert all(truth.values())
'''+s[s.index('all_scores={}'):].replace('N*22','len(data)').replace('s[0,:,1].tolist()','players')
(D/'score.py').write_text(s)
