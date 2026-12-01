import unittest
import numpy as np
from xltn.bt1.advanced import envelope
class EnvelopeChecks(unittest.TestCase):
 def test_symmetry_indexing_and_finite(self):
  x=np.random.default_rng(42).normal(size=(3,480));a=abs(np.fft.fft(x,n=512))
  for cutoff,q in [(.5,8),(1.,16),(2.,32)]:
   out,cep,mask,log=envelope(a,cutoff);self.assertEqual(out.shape,(3,512));self.assertEqual(mask.sum(),2*q+1);np.testing.assert_array_equal(mask,mask[(-np.arange(512))%512]);np.testing.assert_allclose(out,out[:,(-np.arange(512))%512],rtol=1e-10);self.assertTrue(np.isfinite(out).all());np.testing.assert_allclose(np.log(out),log,atol=1e-12)
 def test_flat_and_floor(self):
  out,_,_,_=envelope(np.ones((2,512))*3,1);np.testing.assert_allclose(out,3)
  self.assertTrue(np.isfinite(envelope(np.zeros((1,512)),1)[0]).all())
if __name__=='__main__':unittest.main()
