import unittest
import numpy as np
from xltn.bt1.strong import unit,scores,features
from xltn.artifacts import read_json
class StrongChecks(unittest.TestCase):
 def test_unit_cosine_euclidean(self):
  rng=np.random.default_rng(42);centers=unit(rng.normal(size=(5,1,512)));q=unit(rng.normal(size=(8,512)));m=dict(config=dict(utterance_l2=True),centers=centers);eu=scores(m,q);m['config']['matching']='cosine';cos=scores(m,q);np.testing.assert_allclose(eu**2,2-2*cos,atol=1e-12);self.assertEqual(eu.argmax(),cos.argmax())
 def test_waveform_gain(self):
  x=np.random.default_rng(5).normal(size=16000);dsp=read_json('configs/dsp_baseline.json')
  for norm in ['peak','rms']:
   c=dict(family='fft',nfft=512,waveform_norm=norm);a=features(x,c,dsp)[0];b=features(x*2,c,dsp)[0];np.testing.assert_allclose(a,b,atol=1e-11)
 def test_log_envelope_is_centered(self):
  x=np.random.default_rng(3).normal(size=16000);c=dict(family='fft',nfft=512,cutoff_ms=1.,log_envelope=True);a=features(x,c,read_json('configs/dsp_baseline.json'))[0];self.assertEqual(a.shape[1],512);self.assertTrue(np.isfinite(a).all());np.testing.assert_allclose(a.mean(1),0,atol=1e-12);np.testing.assert_allclose(np.linalg.norm(a,axis=1),1,atol=1e-12)
if __name__=='__main__':unittest.main()
