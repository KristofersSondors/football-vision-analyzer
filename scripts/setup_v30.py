from pathlib import Path
import cv2,numpy as np,sys,json,hashlib
base=Path('outputs/research/holdout-v30')
M='v_ITo3sCnpw_k_c0'+sys.argv[1]
D=base/M
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
N=int((D/'seqinfo.ini').read_text().split('seqLength=')[1].splitlines()[0])
assert 'frameRate=25' in (D/'seqinfo.ini').read_text()
assert len(list(D.glob('*.jpg')))==N
video=D/(M+'.avi')
if not video.exists():
 w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'FFV1'),25,(1280,720))
 for i in range(1,N+1):w.write(cv2.imread(str(D/f'{i:06}.jpg')))
 w.release()
c=cv2.VideoCapture(str(video))
for i in range(1,N+1):assert np.array_equal(c.read()[1],cv2.imread(str(D/f'{i:06}.jpg')))
c.release()
old=base.parent/'holdout-v29'
plan=json.loads((old/'plan.json').read_text())
for f,h in plan['files'].items():assert sha(Path('scripts')/f)==h
plan.update(match=M,frames=N,source='MCG-NJU/SportsMOT val',camera='Full image. Bypass fixed panorama projection and location-specific joins on both arms. No changes to v22-v28 corrections.',labels_sha256=sha(D/'gt.txt'))
(D/'plan.json').write_text(json.dumps(plan,indent=2))
(D/'locked-plan.json').write_text(json.dumps({'sources':{M:{'video':str(video),'video_sha256':sha(video)}}}))
s=Path('scripts/infer_v29.py').read_text().replace('holdout-v29','holdout-v30/'+M).replace('132877',M).replace('5958',str(N)).replace('.mp4','.avi').replace('2a9e204cec07e0198960d47be7b2d8afaa6e59ff14cbfbcb9973a9375d19711d',sha(video))
(D/'infer_v30.py').write_text(s)
