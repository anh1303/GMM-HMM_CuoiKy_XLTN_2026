"""Deterministic gained/lost validation examples, including negative outcomes."""
from pathlib import Path
from xltn.artifacts import *
from xltn.data import load_audio
from xltn.dsp import time_features
from xltn.segmentation import segment,region_selection
from xltn.visualization import review_figure

def main():
 root=Path.cwd();out=root/'experiments/phase01/phase01_v2';cfg=read_json(out/'resolved_config.json');selected=[]
 for data,dim in [('vowels',13),('words',39)]:
  rows={r['file_id']:r for r in read_csv(root/f'preflight/manifests/train_{data}.csv')};pair=read_csv(out/f'contributions/D1_validation_{data}_D{dim}_S3_M1_fold0/paired_predictions.csv')
  for kind,delta in [('gained',1),('lost',-1)]:
   eligible=sorted([r for r in pair if int(r['delta_correct'])==delta],key=lambda r:r['file_id'])
   if not eligible:continue
   p=eligible[0];row=rows[p['file_id']];x,sr,_=load_audio(root/row['relative_path']);measure=time_features(x,sr);segments={};regions={}
   for detector in ['D0','D1']:
    seg,_,_=segment(x,cfg,detector,data,measure);segments[detector]=seg
    if data=='vowels':
     for region in ['middle','D2']:regions[detector+'_'+region]=region_selection(x,seg,cfg,region)
   dest=out/'contributions/error_examples'/f'{data}_{kind}_{row["file_id"]}';review_figure(dest,row,x,sr,measure,segments,regions);selected.append(dict(dataset=data,outcome=kind,selection_rule='lexicographically first among all gained/lost fold0 validation cases',file_id=row['file_id'],true_label_id=row['label_id'],D0_prediction=p['D0_pred'],D1_prediction=p['D1_pred'],figure=str(dest.with_suffix('.png').relative_to(root)),audio_path=row['relative_path'],manual_boundary_status='UNANNOTATED'))
 write_csv(out/'contributions/error_examples.csv',selected)
if __name__=='__main__':main()
