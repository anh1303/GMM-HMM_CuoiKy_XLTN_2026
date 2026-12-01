"""Frozen BT1/BT2 advanced inference; official split remains explicitly gated."""
from pathlib import Path
import argparse,pickle
from xltn.artifacts import read_json,read_csv
from xltn.data import load_audio
from xltn.common.vowel_features import features
from xltn.bt1 import advanced as fft_adv,model as fft_model
from xltn.bt2 import advanced as mfcc_adv
from xltn.evaluation import prediction,export_evaluation

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-official-test',action='store_true');a=p.parse_args();rows=read_csv(a.manifest)
 if any(r.get('split') not in ('train','validation') for r in rows) and not a.allow_official_test:raise ValueError('Non-development split blocked until explicit authorization')
 model=pickle.loads(Path(a.model).read_bytes());c=model['config'];dsp=model.get('dsp',read_json('configs/dsp_baseline.json'));out=[]
 for row in rows:
  try:
   x=load_audio(Path.cwd()/row['relative_path'])[0]
   f=fft_adv.features(x,c,dsp)[0] if c['family']=='fft' else features(x,c,dsp)
   scores=fft_model.scores(model,f) if c['family']=='fft' else mfcc_adv.scores(model,f)
   out.append(prediction(row,scores,model['labels'],-1,'advanced_inference'))
  except Exception as e:out.append(prediction(row,[],model['labels'],-1,'advanced_inference',str(e)))
 export_evaluation(a.output,out,model['labels'])
if __name__=='__main__':main()
