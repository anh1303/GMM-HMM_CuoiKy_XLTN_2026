import unittest
import numpy as np
from xltn.bt2.advanced import scores,fisher_weights
class MatchingChecks(unittest.TestCase):
 def test_soft_limit(self):
  a=np.array([[0.,0.],[2.,1.]]);model=dict(config={'framewise':True},scaler=None,centers=np.array([[[0.,0.],[2.,1.]],[[1.,2.],[3.,4.]]]))
  hard=scores(model,a);model['config']['tau']=1e-8;soft=scores(model,a);np.testing.assert_allclose(hard,soft,atol=1e-7);self.assertTrue(np.isfinite(soft).all())
 def test_k1_decision_identity(self):
  a=np.random.default_rng(42).normal(size=(9,13));mu=np.random.default_rng(4).normal(size=(5,1,13));mean=np.sum((a.mean(0)-mu[:,0,:])**2,axis=1);frame=np.mean(np.sum((a[:,None,:]-mu[None,:,0,:])**2,axis=-1),axis=0);var=np.mean(np.sum((a-a.mean(0))**2,axis=1));np.testing.assert_allclose(frame-mean,var);self.assertEqual(mean.argmin(),frame.argmin())
if __name__=='__main__':unittest.main()
