"""Select the uniform inference view and the original training augmentations."""

import numpy as np

from .labels import DIM, SHORT_VIEWS, T, VIEWS

def encode_views(features, featurizer, video, picks):
    indices = sorted({int(i) for view in picks for i in view})
    decoded = features.read_frames(str(video), np.array(indices))
    assert len(decoded) == len(indices), 'Could not decode requested frames'
    frames = dict(zip(indices, decoded))
    arrays = np.stack([
        featurizer.from_frames([frames[int(i)] for i in view]) for view in picks
    ]).astype(np.float16)
    assert arrays.shape == (len(picks), T, DIM) and np.isfinite(arrays).all()
    return arrays


def uniform_view(features, featurizer, video):
    n, _ = features.video_meta(str(video))
    assert n > 0, 'No video frames'
    picks = features.sample_indices(n, T)
    return encode_views(features, featurizer, video, [picks])[0].astype(np.float32), picks


def training_views(features, n, duration, rng):
    picks = [features.sample_indices(n, T)]
    for _ in range(VIEWS - 1):
        window = (rng.uniform(0, .12), rng.uniform(.88, 1.0))
        picks.append(features.sample_indices(n, T, jitter=True, rng=rng, crop=window))
    if duration > 5.0:
        for _ in range(SHORT_VIEWS):
            length = rng.uniform(1.8, 3.5)
            picks.append(features.sample_indices(
                n, T, jitter=True, rng=rng, crop=(0., min(1., length / duration))))
    return picks
