"""Frozen v31 broadcast holdout. Only redirect camera inputs and experiment outputs."""
import hashlib,json,sys
from pathlib import Path
d=Path("outputs/research/holdout-v32")
clips=['v_i2_L4qquVg0_c009','v_i2_L4qquVg0_c007']
files=['scripts/setup_v30.py','scripts/adapt_v30.py','scripts/broadcast_v31.py','scripts/score_broadcast_v31.py','src/football_vision/tracking/broadcast.py','scripts/infer_v29.py','scripts/repair_v29.py']
locked=dict(clips=clips,policy='Full excerpts, no tuning. Compare jump to fragments per clip. Higher precision, no lost matches, no more IDSW, no new edges or conflicts.',sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})
p=d/'protocol.json'
if p.exists():assert locked==json.loads(p.read_text())
else:p.write_text(json.dumps(locked,indent=2))
for name in files[:4]:
 s=Path(name).read_text().replace('holdout-v30','holdout-v32').replace('broadcast-v31','broadcast-v32').replace('v_ITo3sCnpw_k_c0','v_i2_L4qquVg0_c0').replace('v_I*','v_i*')
 (d/Path(name).name).write_text(s)
