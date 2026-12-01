"""Download only listed BT4 TRAIN files from exact exam Drive. Never official BT4 test."""
import json,urllib.request,time,concurrent.futures,hashlib
from pathlib import Path
P=Path('preflight');folders=json.load(open(P/'logs/word_drive_listing.json'));root=P/'downloads/words/train';tasks=[]
for folder in folders:
 for f in folder['files']:
  name=f['title'];assert Path(name).name==name and name.lower().endswith('.wav');dest=root/folder['speaker']/name;dest.parent.mkdir(parents=True,exist_ok=True);tasks.append((f,dest))
def download(task):
 f,dest=task;t=time.perf_counter()
 try:
  if not (dest.exists() and dest.stat().st_size==int(f['size'])):urllib.request.urlretrieve('https://drive.google.com/uc?export=download&id='+f['id'],dest)
  assert dest.read_bytes()[:4]==b'RIFF';assert dest.stat().st_size==int(f['size'])
  return dict(path=str(dest),id=f['id'],bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),status='PASS',seconds=time.perf_counter()-t)
 except Exception as e:return dict(path=str(dest),id=f['id'],status='FAIL',error=str(e))
start=time.perf_counter();results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
 for i,r in enumerate(pool.map(download,tasks)):
  results.append(r)
  if (i+1)%100==0:print('completed',i+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
(P/'logs/word_download_results.json').write_text(json.dumps(dict(total_seconds=time.perf_counter()-start,files=results),indent=2));print('done',len(results),'failed',sum(r['status']!='PASS' for r in results),flush=True)
