import unittest

import numpy as np

from cricket_cv.activity.features import encode_views, training_views
from cricket_cv.activity.labels import DIM, T
from cricket_cv.activity.weights import make_weights
from cricket_cv.evaluation.outcomes import boundary_scores, selective_scores


class FakeFeatures:
    def sample_indices(self, n, t, **kw):
        return np.linspace(0, n - 1, t).astype(int)

    def read_frames(self, video, indices):
        return list(indices)


class FakeFeaturizer:
    def from_frames(self, frames):
        return np.repeat(np.asarray(frames)[:, None], DIM, axis=1)


class ActivityTests(unittest.TestCase):
    def test_view_shapes_and_float16(self):
        f = FakeFeatures()
        picks = training_views(f, 30, 7., np.random.default_rng(0))
        self.assertEqual(len(picks), 8)
        a = encode_views(f, FakeFeaturizer(), 'stub', picks)
        self.assertEqual(a.shape, (8, T, DIM))
        self.assertEqual(a.dtype, np.float16)
        self.assertEqual(len(training_views(f, 30, 4., np.random.default_rng(0))), 6)

    def test_source_weights(self):
        y = np.tile(np.arange(4), 3)
        sources = np.array(['a'] * 8 + ['b'] * 4)
        groups = np.array([f'g{i // 4}' for i in range(12)])
        cw, sw = make_weights(np.arange(12), y, sources, groups, 'source_group')
        self.assertTrue(np.isfinite(cw).all() and np.isfinite(sw).all())
        self.assertTrue(((sw >= .5) & (sw <= 2.)).all())

    def test_boundary_probability_and_coverage(self):
        y = np.array([0, 1, 2, 3])
        p = np.array([[.8, .1, .05, .05], [.1, .8, .05, .05],
                      [.45, .05, .3, .2], [.1, .1, .2, .6]])
        self.assertEqual(boundary_scores(y, p)['accuracy'], 1.)
        selective = selective_scores(y, p, .7)
        self.assertEqual(selective['accepted'], 2)
        self.assertEqual(selective['coverage'], .5)
        self.assertEqual(selective['accuracy_on_accepted'], 1.)
