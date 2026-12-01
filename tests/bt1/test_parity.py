import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import numpy as np
import vowel_recognition as historical
from xltn.bt1 import model
from xltn.common.vowel_features import features
class FFTParity(unittest.TestCase):
 def test_fit_and_score(self):
  rng=np.random.default_rng(42);rows=[dict(file_id=str(i),speaker_id=str(i%2),label_id=l) for l in model.LABELS for i in range(2)];a=[rng.random((i+2,512)) for i in range(10)];c=dict(family='fft',nfft=512)
  new=model.fit_model(rows,a,c);old=historical.fit_model(rows,a,c);np.testing.assert_array_equal(new['centers'],old['centers']);np.testing.assert_array_equal(model.scores(new,a[0]),historical.scores(old,a[0]))
 def test_frontend(self):
  x=np.random.default_rng(3).normal(size=16000)
  for c in [dict(family='fft',nfft=n,transform=t) for n in [512,1024,2048] for t in ['raw','l2','log']]:np.testing.assert_array_equal(features(x,c,historical.CFG),historical.features(x,c))
if __name__=='__main__':unittest.main()
