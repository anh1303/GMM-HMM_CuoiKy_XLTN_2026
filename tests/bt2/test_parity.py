import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import numpy as np
import vowel_recognition as historical
from xltn.bt2 import model
from xltn.common.vowel_features import features
class MFCCParity(unittest.TestCase):
 def test_fit_score(self):
  rng=np.random.default_rng(42);rows=[dict(file_id=str(i),speaker_id=str(i%2),label_id=l) for l in model.LABELS for i in range(2)];a=[rng.normal(size=(i+3,13)) for i in range(10)]
  for k in [1,3]:
   c=dict(family='mfcc',k=k,standardize=True,balanced=True);new=model.fit_model(rows,a,c);old=historical.fit_model(rows,a,c);np.testing.assert_array_equal(new['centers'],old['centers']);np.testing.assert_array_equal(model.scores(new,a[0]),historical.scores(old,a[0]))
 def test_frontend(self):
  x=np.random.default_rng(3).normal(size=16000);c=dict(family='mfcc',k=3,region='D2');np.testing.assert_array_equal(features(x,c,historical.CFG),historical.features(x,c))
if __name__=='__main__':unittest.main()
