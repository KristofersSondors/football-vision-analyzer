"""Open organizer annotations only after sealing every prediction."""
import json,hashlib,csv
from pathlib import Path
import numpy as np
from infer_v29 import D,M,N,ROOT,sha
from audit_switches_v23 import match
from score_large_v19 import link_audit,transitions,compare_events,Detection,BoundingBox,evaluate_identities
pred={}
for k,item in json.loads((D/'predictions.json').read_text()).items():
    path=D/item['folder']/f'{M}-{k}-pred.npy'
    assert sha(path)==item['sha256']
    pred[k]=np.load(path)
assert list(pred)==['direction','short','clean','paired','interior','guarded','jump']
ref=pred['direction']
assert all(np.array_equal(ref[:,:6],x[:,:6]) for x in pred.values())
label=D/f'{M}.txt'
b=label.read_bytes()
assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()=='cb43a0776e4cc4d85867d3c69d5498011ad99477'
data=np.loadtxt(label,delimiter=',')[:,:6]
print(data.shape,data.min(0),data.max(0))
s=data[np.lexsort((data[:,1],data[:,0]))].reshape(N,22,6)
assert np.all(s[:,:,0]==np.arange(N)[:,None]) and np.all(s[:,:,1]==s[0,:,1]) and len(set(s[0,:,1]))==22
gt=s[:,:,2:].copy()
gt[:,:,2:]+=gt[:,:,:2]
truth={t:[(i+1,box.tolist()) for i,box in enumerate(batch)] for t,batch in enumerate(gt)}
all_scores={}
events={}
assign={}
for k,x in pred.items():
    key=hashlib.sha256(x.tobytes()+b).hexdigest()
    p=D/f'metrics-{key}.json'
    if not p.exists():
        records=[Detection(str(i),int(f),f/25,'player',float(c),BoundingBox(l,t,r,bottom),track_id=int(tid))
                 for i,(f,l,t,r,bottom,c,tid) in enumerate(x)]
        metrics=evaluate_identities(records,truth,list(truth),trackeval_root=ROOT.parent/'dependencies/TrackEval')
        del records
        metrics.pop('limits',None)
        p.write_text(json.dumps(metrics))
    metrics=json.loads(p.read_text())
    ids,idx,_=match(gt,x)
    assert metrics['evaluated_frames']==N and metrics['CLR_TP']==(ids>=0).sum()
    assert metrics['CLR_TP']+metrics['CLR_FP']==len(x)
    metrics['precision']=metrics['CLR_TP']/len(x)
    metrics['recall']=metrics['CLR_TP']/(N*22)
    assign[k]=idx
    events[k]=transitions(x,idx)
    audit=link_audit(x,idx,ref)
    metrics['joins']=len(audit['links'])
    metrics['conflicts']=len(events[k]['transitions'])
    metrics['persistent']=len(events[k]['persistent'])
    metrics['assignment_changes']=int((idx!=assign['direction']).sum())
    all_scores[k]=metrics
    print(k,metrics['IDSW'],metrics['precision'],audit['direct'],audit['window'],metrics['conflicts'],flush=True)
with (D/'scores.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,['stage',*all_scores['direction']])
    w.writeheader()
    for k,v in all_scores.items(): w.writerow(dict(stage=k,**v))
out={}
for i,k in enumerate(pred):
    if not i: continue
    for a in dict.fromkeys(['direction',list(pred)[i-1]]):
        item=link_audit(pred[k],assign[k],pred[a])
        item['fixed_assignments']=link_audit(pred[k],assign[a],pred[a])
        for kind in events[a]:
            old,new=events[a][kind],events[k][kind]
            item[kind]=compare_events(old,new)
            item[kind+'_exact_new']=sorted(set(tuple(v[:4]) for v in new)-set(tuple(v[:4]) for v in old))
        out[a+'-'+k]=item
(D/'audit.json').write_text(json.dumps(out,indent=2))
(D/'results.json').write_text(json.dumps({'match':M,'frames':N,'labels':sha(label),'player_order':s[0,:,1].tolist(),'scores':all_scores},indent=2))
