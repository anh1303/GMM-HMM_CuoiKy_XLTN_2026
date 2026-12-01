from pathlib import Path
import difflib
src=Path('preflight/reference_code/upstream_hmm');dst=Path('preflight/reference_code/hmm_work')
orig=(src/'hmm_train.py').read_text()
new=orig.replace('                startprob_prior=start_prob,\n','').replace('                transmat_prior=trans_matrix,\n','').replace('            self.model[cname].fit(', '            self.model[cname].startprob_ = start_prob\n            self.model[cname].transmat_ = trans_matrix\n            self.model[cname].fit(')
(dst/'hmm_train.py').write_text(new)
(P:=Path('preflight/reference_code/hmm_initialization.patch')).write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile='upstream/hmm_train.py',tofile='hmm_work/hmm_train.py')))
