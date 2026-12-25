"""Load either verified activity ensemble and average class probabilities."""

import numpy as np
import torch

from .features import uniform_view
from .labels import ACTIVITIES, DIM, T
from .reference import load_reference

SCENE_DIM = 768


def checkpoint_spec(saved):
    """Validate the two checkpoint formats used in the completed experiments."""
    if list(saved['classes']) != ACTIVITIES or saved['t'] != T:
        raise ValueError('Activity class order or temporal length does not match')
    if len(saved['state_dicts']) != 3:
        raise ValueError('Expected three ensemble members')

    model = saved['model']
    in_dim = int(saved['in_dim'])
    selection = saved.get('feature_slice')
    signal = bool(saved['use_signal'])
    crops = bool(saved['use_crops'])

    if model == 'gated' and in_dim == DIM and signal and crops and selection is None:
        return model, in_dim, None

    if model == 'concat' and in_dim == SCENE_DIM and not signal and not crops:
        if (not isinstance(selection, (list, tuple))
                or any(type(i) is not int for i in selection)
                or list(selection) != list(range(SCENE_DIM))):
            raise ValueError('Scene-only checkpoint requires the verified first 768 scene features')
        return model, in_dim, np.asarray(selection, dtype=np.int64)

    raise ValueError('Unsupported activity checkpoint metadata')


def load_ensemble(checkpoint, build_model, device='cuda'):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model_type, in_dim, selection = checkpoint_spec(saved)

    models = []
    for state in saved['state_dicts']:
        model = build_model(model_type, in_dim, len(ACTIVITIES), T).to(device).eval()
        model.load_state_dict(state, strict=True)
        models.append(model)
    return models, selection


@torch.no_grad()
def predict_ensemble(models, features, device='cuda', *, feature_slice=None):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 3 or features.shape[1:] != (T, DIM):
        raise ValueError(f'Expected (batch, {T}, {DIM}) full features')
    if not np.isfinite(features).all():
        raise ValueError('Non-finite activity input')
    if feature_slice is not None:
        features = features[..., feature_slice]

    tensor = torch.tensor(features, device=device)
    probs = np.mean([model(tensor)[0].softmax(-1).cpu().numpy()
                     for model in models], axis=0)
    if not np.isfinite(probs).all():
        raise ValueError('Non-finite activity probabilities')
    return probs


class ActivityPredictor:
    def __init__(self, checkpoint, detector, code, dino_dir):
        self.features, build_model = load_reference(code, dino_dir)
        # Keep the original full extractor so the verified cache layout is unchanged.
        self.models, self.feature_slice = load_ensemble(checkpoint, build_model)
        self.fz = self.features.ClipFeaturizer(t=T, use_signal=True,
                                               crop_detector=str(detector))
        if self.fz.dim != DIM:
            raise ValueError(f'Unexpected feature dimension: {self.fz.dim}')

    def predict(self, video):
        x, indices = uniform_view(self.features, self.fz, video)
        probs = predict_ensemble(self.models, x[None],
                                 feature_slice=self.feature_slice)[0]
        i = int(probs.argmax())
        return {
            'activity': ACTIVITIES[i],
            'activity_confidence': float(probs[i]),
            'probabilities': {c: float(probs[j]) for j, c in enumerate(ACTIVITIES)},
            'sampled_indices': [int(j) for j in indices],
            'scope': 'whole_delivery_clip',
            'supported_classes': ACTIVITIES,
            'unsupported_classes': ['legbye'],
        }
