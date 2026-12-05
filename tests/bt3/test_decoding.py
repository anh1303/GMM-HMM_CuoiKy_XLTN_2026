"""Check both endpoint rules against an exhaustive sum over a small HMM."""
import itertools
import unittest

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from xltn.bt3.decoding import final_log_likelihood, final_viterbi


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.model = GaussianHMM(n_components=3, covariance_type="diag", init_params="")
        self.model.startprob_ = np.array([1., 0., 0.])
        self.model.transmat_ = np.array([[.8, .2, 0.], [0., .7, .3], [0., 0., 1.]])
        self.model.means_ = np.array([[0.], [1.], [2.]])
        self.model.covars_ = np.ones((3, 1))

    def test_forward_sum_and_viterbi_max_agree_with_enumeration(self):
        model = self.model
        frames = np.array([[0.], [.1], [.2], [.3], [.4]])
        emissions = model._compute_log_likelihood(frames)
        paths = {}
        for path in itertools.product(range(3), repeat=len(frames)):
            if path[0] != 0 or path[-1] != 2:
                continue
            transitions = model.transmat_[path[:-1], path[1:]]
            if np.all(transitions > 0):
                paths[path] = np.log(transitions).sum() + emissions[np.arange(len(path)), path].sum()
        forward = final_log_likelihood(model, frames)
        best, states = final_viterbi(model, frames)
        self.assertAlmostEqual(forward, logsumexp(list(paths.values())))
        self.assertAlmostEqual(best, max(paths.values()))
        self.assertTupleEqual(tuple(states), max(paths, key=paths.get))
        self.assertLess(best, forward)
        self.assertLess(forward, model.score(frames))
        self.assertNotEqual(model.decode(frames)[1][-1], states[-1])

    def test_too_few_frames_for_final_state(self):
        frames = np.zeros((2, 1))
        self.assertEqual(final_log_likelihood(self.model, frames), -np.inf)
        with self.assertRaisesRegex(ValueError, "No finite Viterbi path"):
            final_viterbi(self.model, frames)
