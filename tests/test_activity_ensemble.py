"""CPU-only format and feature-slice checks for the two ensemble variants."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cricket_cv.activity.ensemble import checkpoint_spec, load_ensemble, predict_ensemble
    from cricket_cv.activity.labels import ACTIVITIES, DIM, T


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class EnsembleTests(unittest.TestCase):
    def metadata(self, scene=False):
        saved = dict(classes=ACTIVITIES, t=T, model='concat' if scene else 'gated',
                     in_dim=768 if scene else DIM, use_signal=not scene,
                     use_crops=not scene, state_dicts=[{}, {}, {}])
        if scene:
            saved['feature_slice'] = list(range(768))
        return saved

    def test_checkpoint_formats(self):
        self.assertIsNone(checkpoint_spec(self.metadata())[2])
        np.testing.assert_array_equal(checkpoint_spec(self.metadata(True))[2], np.arange(768))

    def test_wrong_scene_slice_rejected(self):
        saved = self.metadata(True)
        saved['feature_slice'][-1] = 2316
        with self.assertRaises(ValueError):
            checkpoint_spec(saved)

    def test_missing_slice_rejected(self):
        saved = self.metadata(True)
        del saved['feature_slice']
        with self.assertRaises(ValueError):
            checkpoint_spec(saved)

    def test_both_models_load_and_slice(self):
        class Head(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.fc = torch.nn.Linear(dim, 4)

            def forward(self, x):
                return (self.fc(x.mean(dim=1)),)

        def build(model, dim, classes, t):
            return Head(dim)

        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, T, DIM)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            for scene in (False, True):
                saved = self.metadata(scene)
                model = Head(saved['in_dim']).eval()
                saved['state_dicts'] = [model.state_dict() for _ in range(3)]
                path = Path(temp) / 'model.pt'
                torch.save(saved, path)
                models, selection = load_ensemble(path, build, device='cpu')
                probs = predict_ensemble(models, x, 'cpu', feature_slice=selection)
                expected_x = x[..., :768] if scene else x
                with torch.no_grad():
                    expected = model(torch.tensor(expected_x))[0].softmax(-1).numpy()
                np.testing.assert_allclose(probs, expected, atol=1e-6)
                if scene:
                    changed = x.copy()
                    changed[..., 768:] += 100
                    np.testing.assert_allclose(
                        predict_ensemble(models, changed, 'cpu', feature_slice=selection),
                        probs, atol=1e-6)
