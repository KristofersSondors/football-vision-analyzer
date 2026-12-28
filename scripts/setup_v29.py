"""Build length-aware copies in isolated scratch space. Never patch the original trackers."""
import json
from pathlib import Path
from infer_v29 import D,M,N,VIDEO,sha
code=D/'code'
code.mkdir(exist_ok=True)
for f,h in json.loads((D/'plan.json').read_text())['files'].items():
    assert sha(Path('scripts')/f)==h
assert sha(VIDEO)=='2a9e204cec07e0198960d47be7b2d8afaa6e59ff14cbfbcb9973a9375d19711d'
(D/'locked-plan.json').write_text(json.dumps({'sources':{M:{'video':str(VIDEO),'video_sha256':sha(VIDEO)}}}))
for name in ['crops_v22','flow_v28']:
    s=Path('scripts',name+'.py').read_text().replace('range(3000)',f'range({N})')
    (code/(name+'.py')).write_text(s)
s=Path('scripts/replay_large_v19.py').read_text()
s=s[:s.index('def verify(')]+s[s.index('def torso('):]
s=s[:s.index('if __name__')]
s=s.replace('from infer_large_v19 import BASE, CLIPS, OUT, ROOT, STARTS, WEIGHT, sha','from infer_v29 import BASE, CLIPS, ROOT, STARTS, D, M, N, VIDEO, sha')
s=s.replace('3000','N').replace('2999','N-1').replace('start + 100','min(start + 100,N)')
s=s.replace('RAW_DIR = OUT','''from pathlib import Path
from dataclasses import replace
from benchmark_player_runtime_memory import run_arm
# Same university field and panoramic viewpoint as 118575. Reuse its
# painted-line calibration and field polygon without player labels.
for table in (pitch_memory.LANDMARKS, panorama_link.EXTRA, line_refinement.LINES,
              edge_refinement.REVISION, edge_refinement.TRACES):
    table[M] = table["118575"]

arm=sys.argv[1]
src={"small":"crossing-repair-v16","v19":"football-large-v19",
     "v19b":"football-large-v19/threshold40","v21":"hard-large-v21"}[arm]
OUT=D/src
OUT.mkdir(exist_ok=True,parents=True)
RAW_DIR=D/("v19" if arm=="v19b" else arm)
WEIGHT=Path(read(BASE/"candidate.json")["checkpoint"]) if arm=="small" else (
    ROOT/"hard-large-v21/training/best.pth" if arm=="v21" else ROOT/"football-large-v19/training/epoch-4.pth")
def original(m, frames, field, record):
    cache=D/"coco-tracks.jsonl"
    batches={t:[] for t in frames}
    if not cache.exists():
        config=configuration(m)
        for start in STARTS:
            with np.load(D/"coco"/f"{m}-{start}.npz") as data:
                assert data["weight"].item()=="coco-small"
                assert np.array_equal(data["frames"],np.arange(start,min(start+100,N)))
                for i,(t,l,a,r,b,c,tile) in enumerate(data["rows"]):
                    if c>=0.35:
                        batches[int(t)].append(Detection(f"o-{start}-{i}",int(t),t/25,"player",float(c),BoundingBox(l,a,r,b),source_class_id=1))
        obs={f:prepare_observations(v,config,field_filter=field) for f,v in batches.items()}
        rows=run_arm(obs,{},config,"bytetrack")[0]
        assert rows
        with cache.with_suffix(".tmp").open("w") as stream:
            for row in rows:
                print(json.dumps(row.to_dict()),file=stream)
        cache.with_suffix(".tmp").replace(cache)
        batches={t:[] for t in frames}
    with cache.open() as stream:
        for line in stream:
            row=Detection.from_dict(json.loads(line))
            batches[row.frame_index].append(row)
    return {f:field.partition(rows)[0] for f,rows in batches.items()}
hard.original_stream=original''')
s=s.replace('p = read(ROOT / "camera-scale-player-training-20261113-v1/locked-plan.json")','p = read(D/"locked-plan.json")').replace('height=1080','height=1084')
s=s[:s.index('    if (threshold, OUT)')]+s[s.index('    if m not in CLIPS:'):]
s=s.replace('read(BASE / "locked-plan.json")','read(D / "locked-plan.json")')
s+="""
if __name__=='__main__':
    run(M,threshold=.40 if arm=='v19b' else .35)
    digest=sha(OUT/f'{M}-direction-pred.npy')
    if arm=='small':
        (OUT/'selected-baseline.json').write_text(json.dumps({'clips':{M:{'sha256':digest}}}))
    else:
        (OUT/f'{M}-scores.json').write_text(json.dumps({'large':{'sha256':digest}}))
"""
(code/'replay.py').write_text(s)
