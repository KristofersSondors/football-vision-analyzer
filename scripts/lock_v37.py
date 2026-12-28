from pathlib import Path
import hashlib,json,os,zipfile
d=Path("outputs/research/holdout-v37")
clips=['v_G-vNjfx1GGc_c600','v_G-vNjfx1GGc_c004']
files=[]
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for v in ['broadcast-v31','pan-v33','pan-v34','pan-v35','pan-v36']:
 with zipfile.ZipFile(Path(os.environ["DELIVER"])/(v+'.zip')) as z:
  for f in z.namelist():
   if f.endswith('.py'):
    assert Path(f).read_bytes()==z.read(f)
    files.append(f)
for m,row in json.loads((d.parent/'pan-v36/selected.json').read_text()).items():
 assert sha(d.parent/'pan-v36'/m/'supported.npy')==row['sha256']
for name in ['setup_v30','adapt_v30','broadcast_v31']:
 p=Path('scripts')/(name+'.py')
 files.append(str(p))
 s=p.read_text().replace('holdout-v30','holdout-v37').replace('broadcast-v31','broadcast-v37').replace('v_ITo3sCnpw_k_c0','v_G-vNjfx1GGc_c').replace('v_I*','v_G*')
 (d/p.name).write_text(s)
protocol=dict(clips=clips,policy='v35 linked vs v36 supported on both full sequences. No tuning. No lost matches, no added incorrect links. Report added switches and all ambiguous links.',files={p:sha(p) for p in files})
p=d/'protocol.json'
if p.exists():assert protocol==json.loads(p.read_text())
else:p.write_text(json.dumps(protocol,indent=2))
