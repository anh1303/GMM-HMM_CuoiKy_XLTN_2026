"""Train manifests, explicit label joins and speaker-disjoint folds."""
from pathlib import Path
import csv,re,unicodedata,zipfile,xml.etree.ElementTree as ET
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from .artifacts import sha256,digest,read_csv

def read_manifest(path,root,verify_hash=True):
 rows=read_csv(path)
 if not rows or len({r['file_id'] for r in rows})!=len(rows):raise ValueError('Empty manifest or duplicate IDs')
 for r in rows:
  # Phase01 deliberately refuses test/reference manifests; future inference is a distinct entry point.
  if r['split'] not in ('train','train_word'):raise ValueError('Phase01 accepts train manifests only')
  p=(Path(root)/r['relative_path']).resolve()
  if not p.is_relative_to(Path(root).resolve()) or not p.is_file():raise ValueError('Invalid data path')
  if r['decode_status']!='PASS':raise ValueError('Manifest contains undecodable input '+r['file_id'])
  if verify_hash and sha256(p)!=r['sha256']:raise ValueError('Changed raw data '+r['file_id'])
 return rows

def load_audio(path,target_sr=16000,allow_downmix=False,allow_resample=False):
 x,sr=sf.read(path,dtype='float64',always_2d=True);notes=[]
 if not len(x) or not np.isfinite(x).all():raise ValueError('Empty/nonfinite signal')
 if x.shape[1]!=1:
  if not allow_downmix:raise ValueError('Unexpected channel count; enable explicit downmix')
  notes.append('downmix_mean');x=x.mean(axis=1,keepdims=True)
 x=x[:,0]
 if sr!=target_sr:
  if not allow_resample:raise ValueError('Unexpected sample rate; enable explicit anti-alias resampling')
  q=gcd(sr,target_sr);x=resample_poly(x,target_sr//q,sr//q);notes.append(f'resample_poly:{sr}->{target_sr}');sr=target_sr
 if np.max(abs(x))==0:raise ValueError('All-zero signal')
 return x,sr,notes

def parse_word_filename(path,label_map,strict_speaker=True):
 p=Path(path);m=re.fullmatch(r'([A-Za-z]+)(\d{1,3})\.wav',p.name,re.I)
 if not m:raise ValueError('Unrecognized word filename: '+p.name)
 code=f'VC{int(m[2]):03d}'
 if code not in label_map:raise ValueError('Unknown word code '+code)
 if strict_speaker and m[1].upper()!=p.parent.name.upper():raise ValueError('Speaker prefix/folder conflict')
 return p.parent.name,code,label_map[code]

def read_word_labels(docx):
 with zipfile.ZipFile(docx) as z:root=ET.fromstring(z.read('word/document.xml'))
 ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};labels={}
 for row in root.findall('.//w:tr',ns):
  cells=[''.join(t.text or '' for t in cell.findall('.//w:t',ns)).strip() for cell in row.findall('w:tc',ns)]
  for i,key in enumerate(cells[:-1]):
   if re.fullmatch(r'VC\d{3}',key):
    if key in labels:raise ValueError('Duplicate label code '+key)
    labels[key]=unicodedata.normalize('NFC',cells[i+1])
 if set(labels)!={f'VC{i:03d}' for i in range(1,53)} or len(set(labels.values()))!=52:raise ValueError('Invalid TextLabels coverage/collisions')
 return dict(sorted(labels.items()))

def load_folds(path,rows):
 folds=read_csv(path);lookup={r['file_id']:r for r in rows}
 if len(folds)!=len(rows) or set(r['file_id'] for r in folds)!=set(lookup):raise ValueError('Fold coverage/duplicate IDs')
 speakers={};result={}
 for r in folds:
  fid=r['file_id'];fold=int(r['validation_fold'])
  if r['speaker_id']!=lookup[fid]['speaker_id']:raise ValueError('Fold speaker mismatch')
  speakers.setdefault(r['speaker_id'],set()).add(fold);result[fid]=fold
 if set(result.values())!=set(range(5)) or any(len(v)!=1 for v in speakers.values()):raise ValueError('Invalid grouped folds')
 for fold in range(5):
  train=[r for r in rows if result[r['file_id']]!=fold];val=[r for r in rows if result[r['file_id']]==fold]
  if set(r['speaker_id'] for r in train)&set(r['speaker_id'] for r in val):raise ValueError('Speaker leakage')
  if set(r['label_id'] for r in train)!=set(r['label_id'] for r in rows):raise ValueError('Missing train class')
 return result

def fold_records(rows,folds,fold):return ([r for r in rows if folds[r['file_id']]!=fold],[r for r in rows if folds[r['file_id']]==fold])
