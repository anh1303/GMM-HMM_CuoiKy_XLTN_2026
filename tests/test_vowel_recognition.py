import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from vowel_recognition import *
class Checks(unittest.TestCase):
 def test_distance(self):
  m=dict(config={},centers=np.array([[[0.,0.]],[[3.,4.]]]),scaler=None)
  np.testing.assert_allclose(scores(m,np.array([[0.,0.]])),[0,-5])
 def test_framewise(self):
  m=dict(config={'framewise':True},centers=np.array([[[0.],[2.]],[[1.],[1.]]]),scaler=None)
  np.testing.assert_allclose(scores(m,np.array([[0.],[2.]])),[0,-1])
 def test_scaler_train_and_speaker_mean(self):
  r=[dict(file_id=str(i),label_id=l,speaker_id=str(i)) for l in LABELS for i in range(2)]
  a=[np.full((i+2,13),i%2,dtype=float) for i in range(10)]
  m=fit_model(r,a,dict(family='mfcc',k=1));np.testing.assert_allclose(m['centers'],.5)
  m=fit_model(r,a,dict(family='mfcc',k=1,standardize=True));np.testing.assert_allclose(m['scaler'].mean_,np.vstack(a).mean(0))
if __name__=='__main__':unittest.main()
