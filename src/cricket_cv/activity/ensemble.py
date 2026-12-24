"""Load the Phase 4B gated ensemble and average class probabilities."""

import numpy as np
import torch

from .features import uniform_view
from .labels import ACTIVITIES, DIM, T
from .reference import load_reference

def load_ensemble(checkpoint, build_model, device='cuda'):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert list(saved['classes']) == ACTIVITIES
    assert saved['model'] == 'gated' and saved['in_dim'] == DIM and saved['t'] == T
    assert saved['use_signal'] and saved['use_crops'] and len(saved['state_dicts']) == 3

    models = []
    for state in saved['state_dicts']:
        model = build_model('gated', DIM, len(ACTIVITIES), T).to(device).eval()
        model.load_state_dict(state, strict=True)
        models.append(model)
    return models


@torch.no_grad()
def predict_ensemble(models, features, device='cuda'):
    tensor = torch.tensor(features, device=device)
    probs = np.mean([model(tensor)[0].softmax(-1).cpu().numpy()
                     for model in models], axis=0)
    assert np.isfinite(probs).all()
    return probs


class ActivityPredictor:
    def __init__(self, checkpoint, detector, code, dino_dir):
        self.features, build_model = load_reference(code, dino_dir)
        self.fz = self.features.ClipFeaturizer(t=T, use_signal=True, crop_detector=str(detector))
        assert self.fz.dim == DIM
        self.models = load_ensemble(checkpoint, build_model)

    def predict(self, video):
        x, indices = uniform_view(self.features, self.fz, video)
        probs = predict_ensemble(self.models, x[None])[0]
        i = int(probs.argmax())
        return {
            'activity': ACTIVITIES[i],
            'activity_confidence': float(probs[i]),
            'probabilities': {c: float(probs[j]) for j, c in enumerate(ACTIVITIES)},
            'sampled_indices': [int(i) for i in indices],
            'scope': 'whole_delivery_clip',
            'supported_classes': ACTIVITIES,
            'unsupported_classes': ['legbye'],
        }
