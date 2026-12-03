"""Focused coverage of promotion changes and new segmentation/evaluation contracts."""
import unittest,tempfile,copy,ast,csv
from pathlib import Path
import numpy as np
from scipy.fft import dct
from xltn.artifacts import read_json,read_csv
from xltn.data import read_manifest,load_folds,read_word_labels,parse_word_filename,load_audio
from xltn.dsp import frames,time_features,magnitude_spectrum
from xltn.segmentation import segment,region_selection
from xltn.features import extract,FeatureCache,fft_features
from xltn.evaluation import prediction,metrics,aggregate_folds

ROOT=Path(__file__).resolve().parents[1];CFG=read_json(ROOT/'configs/dsp_baseline.json')
class SharedPipelineTests(unittest.TestCase):
 def test_config_rejects_unsupported_convention(self):
  from xltn.config import validate_config
  self.assertEqual(validate_config(copy.deepcopy(CFG))['version'],CFG['version']);bad=copy.deepcopy(CFG);bad['mfcc']['include_c0']=False
  with self.assertRaises(ValueError):validate_config(bad)
 @unittest.skipUnless(all((ROOT / p).is_file() for p in ['preflight/scripts/audit.py', 'preflight/scripts/reference_checks.py']), 'So sánh lịch sử chỉ chạy khi có mã kiểm tra local')
 def test_promoted_numeric_parity(self):
  # Execute only the old pure function definitions, not lab main/import side effects.
  env={'np':np,'dct':dct}
  for path,names in [('preflight/scripts/audit.py',['frames','measures']),('preflight/scripts/reference_checks.py',['mfcc'])]:
   text=(ROOT/path).read_text();tree=ast.parse(text)
   for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in names:exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),env)
  row=read_csv(ROOT/'preflight/manifests/train_vowels.csv')[0];x,sr,_=load_audio(ROOT/row['relative_path']);old=env['measures'](x,sr);new=time_features(x);seg,_,_=segment(x,CFG)
  self.assertEqual((seg.start,seg.end),(old['st'],old['en']))
  for oldkey,newkey in [('E','energy'),('MA','ma'),('Z','zcr_count')]:np.testing.assert_array_equal(old[oldkey],new[newkey])
  c,*_=env['mfcc'](x,sr);full,_=extract(x,CFG);np.testing.assert_allclose(c,full[:,:13],rtol=1e-12,atol=1e-12)
 def test_frames_fft_and_short(self):
  x=np.sin(2*np.pi*1000*np.arange(16000)/16000);a,starts=frames(x);self.assertEqual(a.shape,(98,480));self.assertEqual(starts[-1],15520)
  for n in [512,1024,2048]:
   mag=magnitude_spectrum(a,n);self.assertEqual(mag.shape,(98,n));self.assertEqual(np.fft.fftfreq(n,1/16000)[np.argmax(mag[0,:n//2])],1000)
  y,_=extract(np.array([0.,.1,.2]),CFG);self.assertEqual(y.shape,(1,39));self.assertTrue(np.isfinite(y).all())
  with self.assertRaises(ValueError):segment(np.zeros(1000),CFG)
  with self.assertRaises(ValueError):magnitude_spectrum(a,128)
 def test_hysteresis_impulse_and_pause(self):
  rng=np.random.default_rng(42);x=rng.normal(0,1e-5,32000);x[1000]=1;x[9000:16000]+=.1*np.sin(2*np.pi*220*np.arange(7000)/16000);x[20000:26000]+=.1*np.sin(2*np.pi*220*np.arange(6000)/16000)
  d0,_,_=segment(x,CFG,'D0');d1,_,_=segment(x,CFG,'D1');self.assertLess(d0.start,2000);self.assertGreater(d1.start,7000);self.assertLess(d1.start,10000);self.assertGreater(d1.end,26000);self.assertTrue(d1.start<17000<d1.end)
 def test_D2_equal_length_and_non_silent(self):
  rng=np.random.default_rng(2);x=np.r_[rng.normal(0,1e-5,8000),.2*np.sin(2*np.pi*220*np.arange(16000)/16000),rng.normal(0,1e-5,8000)];seg,_,_=segment(x,CFG);mid=region_selection(x,seg,CFG);stable=region_selection(x,seg,CFG,'D2');self.assertEqual(mid['n_frames'],stable['n_frames']);self.assertGreaterEqual(stable['active_fraction'],.8);self.assertGreaterEqual(stable['start'],seg.start);self.assertLessEqual(stable['end'],seg.end)
 def test_cache_invalidation(self):
  x=np.sin(2*np.pi*220*np.arange(4000)/16000);seg,_,_=segment(x,CFG);reg=region_selection(x,seg,CFG);row={'sha256':'a'*64,'file_id':'toy'}
  with tempfile.TemporaryDirectory() as tmp:
   cache=FeatureCache(tmp,CFG,'manifest','code');a=cache.get(row,x,seg,reg);b=cache.get(row,x,seg,reg);np.testing.assert_array_equal(a,b);self.assertTrue(cache.records[-1]['hit'])
   cfg=copy.deepcopy(CFG);cfg['mfcc']['preemphasis']=.95;other=FeatureCache(tmp,cfg,'manifest','code');other.get(row,x,seg,reg);self.assertNotEqual(cache.records[0]['key'],other.records[0]['key'])
 def test_training_manifest_and_labels(self):
  for m,f in [('train_vowels','proposed_vowel_folds'),('train_words','proposed_word_folds')]:
   rows=read_manifest(ROOT/f'preflight/manifests/{m}.csv',ROOT,verify_hash=False);folds=load_folds(ROOT/f'preflight/manifests/{f}.csv',rows);self.assertEqual(len(folds),len(rows))
  labels=read_word_labels(ROOT/'preflight/downloads/words/TextLabels.docx');self.assertEqual(labels['VC052'],'Thổ địa');self.assertEqual(parse_word_filename('A/A1.WAV',labels)[1],'VC001')
  with self.assertRaises(ValueError):parse_word_filename('A/B01.wav',labels)
  with self.assertRaises(ValueError):read_manifest(ROOT/'preflight/manifests/test_vowels_integrity.csv',ROOT,verify_hash=False)
 def test_GMMHMM_adapter(self):
  from xltn.acoustic import fit_gmmhmm
  rng=np.random.default_rng(42);seq=[np.r_[rng.normal(-1,.4,(30,2)),rng.normal(1,.4,(30,2))] for _ in range(4)];cfg=copy.deepcopy(CFG['hmm_pilot']);cfg['max_iter']=3;model,health=fit_gmmhmm(seq,2,2,cfg)
  self.assertEqual(len(health['history']),4);self.assertEqual(health['history'][0]['em_updates'],0);self.assertTrue(np.isfinite(model.score(seq[0])));self.assertTrue(np.all(model.covars_>=.001));self.assertEqual(model.transmat_[1,0],0);self.assertEqual(health['save_load_abs_error'],0)
 def test_failure_denominator_unknown_truth_and_ties(self):
  labels=['a','e'];one=prediction(dict(file_id='x',speaker_id='S',label_id='a'),[1,1],labels,0,'r');self.assertEqual(one['pred_label_id'],'a');two=prediction(dict(file_id='y',label_id='e'),[],labels,1,'r','bad signal');m=aggregate_folds([one,two],labels);self.assertEqual(m['accuracy'],.5);self.assertEqual(m['confusion_counts'][1][-1],1);self.assertAlmostEqual(m['fold_accuracy_sample_sd'],2**-.5)
  unknown=prediction(dict(file_id='u'),[1,0],labels,0,'r');self.assertIsNone(metrics([unknown],labels)['accuracy'])
if __name__=='__main__':unittest.main(verbosity=2)
