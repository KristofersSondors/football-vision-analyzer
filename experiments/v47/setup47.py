from pathlib import Path
import cv2,json
d=Path("outputs/research/holdout-v47")
src=d/"SNGS-033"
a=json.loads((src/"Labels-GameState.json").read_text())
import hashlib,sys
base=d.parent
v=base/'pitch-v44'
o=base/'pitch-v46'
n='v_SNGS033_c033'
p=d/n
p.mkdir(exist_ok=True)
w=base/'validation-v47'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def lock():
 files=[*Path('src/football_vision').rglob('*.py'),*Path('scripts').glob('*.py'),*Path('experiments/v46').glob('*.py'),*d.glob('*.py'),w/'predict_v47.py',*v.glob('*.joblib'),*[f.with_suffix('.npy') for f in v.glob('*.joblib')],o/'full.joblib',base/'reid-v38/results/projection.npy',src/'Labels-GameState.json']
 assert len(list(v.glob('*.joblib')))==5
 assert {x['model'] for x in json.loads((o/'candidate.json').read_text()).values()}=={sha(o/'full.joblib')}
 rec=dict(clips=[n],source='SoccerNet/SN-GSR-2024 valid SNGS-033',policy='Full 750 frames, players and keepers, v44 consensus vs frozen v46 full. Precision >=.95, no recall loss, no extra switches or incorrect joins. No tuning.',files={str(f):sha(f) for f in files})
 path=d/'protocol.json'
 if path.exists():assert json.loads(path.read_text())==rec
 else:path.write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
 if 'verify' in sys.argv:lock();quit()
 def adapt(s):return s.replace('v45','v47').replace('v_2QhNRucNC7E_c','v_SNGS033_c').replace('v_2Q*','v_SNGS*').replace('MCG-NJU/SportsMOT val','SoccerNet SNGS-033')
 for f in ['setup_v30','adapt_v30','broadcast_v31','test_holdout_v37']:
  (d/(f+'.py')).write_text(adapt((base/'holdout-v45'/(f+'.py')).read_text()))
 (w/'predict_v47.py').write_text(adapt((base/'validation-v45/predict_v45.py').read_text()))
 lock()
 assert len(a['images'])==750 and a['info']['frame_rate']==25
 frames={}
 for im in a['images']:
  assert im['has_labeled_person'] and not im['ignore_regions_x']
  name=im['file_name']
  frames[im['image_id']]=int(name[:-4])
  img=cv2.imread(str(src/'img1'/name))
  assert img.shape[:2]==(1080,1920)
  cv2.imwrite(str(p/name),cv2.resize(img,(1280,720),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,100])
 rows=[]
 for obj in a['annotations']:
  if obj['category_id'] not in [1,2]:continue
  b=obj['bbox_image']
  rows.append([frames[obj['image_id']],obj['track_id'],*[b[k]*2/3 for k in ('x','y','w','h')],1,1,1])
 assert len(set((x[0],x[1]) for x in rows))==len(rows)
 (p/'gt.txt').write_text(''.join(','.join(map(str,row))+'\n' for row in sorted(rows)))
 (p/'seqinfo.ini').write_text('seqLength=750\nframeRate=25\n')
 print('ready',len(rows))
