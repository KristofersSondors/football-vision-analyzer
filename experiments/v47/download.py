import requests,time,zipfile,concurrent.futures,os,json
from pathlib import Path
d=Path('outputs/research/holdout-v47')
url='https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/main/valid.zip'
size=11169497921
def get(bounds):
 a,b=bounds
 f=d/f'part{a}'
 if f.exists() and f.stat().st_size==b-a:return f
 for i in range(5):
  try:
   r=requests.get(url,headers={'Range':f'bytes={a}-{b-1}'},timeout=60)
   assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{size}' and len(r.content)==b-a
   f.write_bytes(r.content)
   return f
  except Exception as e: print(a,type(e).__name__,flush=True);time.sleep(i+1)
 raise RuntimeError(a)
# Read ZIP central directory, then fetch only sequence 033.
class Archive:
 def __init__(self):self.pos=0
 def tell(self):return self.pos
 def seekable(self):return True
 def seek(self,p,whence=0):
  self.pos=[0,self.pos,size][whence]+p
  return self.pos
 def read(self,n=-1):
  a=self.pos
  b=size if n<0 else min(size,a+n)
  self.pos=b
  if a>=tail:return end[a-tail:b-tail]
  return body[a:b]
tail=size-8*2**20
end=get((tail,size)).read_bytes()
with zipfile.ZipFile(Archive()) as z:
 names=[p for p in z.infolist() if p.filename.startswith('SNGS-033/')]
 last=max(names,key=lambda p:p.header_offset)
 stop=last.header_offset+last.compress_size+1024
 print(len(names),names[2].filename,last.filename,stop,flush=True)
 assert stop<800*2**20
 step=8*2**20
 with concurrent.futures.ThreadPoolExecutor(7) as pool:
  body=b''.join(f.read_bytes() for f in pool.map(get,[(a,min(a+step,stop)) for a in range(0,stop,step)]))
 for p in names:
  if p.is_dir():continue
  assert '..' not in p.filename
  z.extract(p,d)
 print('CRC verified',len(names))
