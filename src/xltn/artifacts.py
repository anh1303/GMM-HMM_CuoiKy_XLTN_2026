"""Portable evidence paths and deterministic content keys."""
from pathlib import Path
import hashlib,json,csv,platform,importlib.metadata as md,subprocess,datetime

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def write_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def read_csv(path):
 with Path(path).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write_csv(path,rows,fields=None):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def source_hash():return digest({p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
def environment():
 return dict(python=platform.python_version(),platform=platform.platform(),cpu_arch=platform.machine(),versions={p:md.version(p) for p in ['numpy','scipy','soundfile','librosa','scikit-learn','hmmlearn','matplotlib']})
def provenance(root,config,manifests):
 root=Path(root)
 return dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),code_content_sha256=source_hash(),runner_sha256=sha256(root/'scripts/run_phase01.py'),config=config,config_sha256=digest(config),manifests={k:sha256(root/v) for k,v in manifests.items()},environment=environment(),seed=config['seed'],official_test_status='NOT_RUN_SEALED')
