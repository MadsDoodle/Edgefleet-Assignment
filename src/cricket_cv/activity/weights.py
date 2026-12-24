"""The three development-only weighting strategies from Phase 4B."""
from collections import Counter

import numpy as np

STRATEGIES = ('reference', 'tempered_class', 'source_group')


def make_weights(indices, y, sources, groups, method):
    if method not in STRATEGIES:
        raise ValueError(method)
    yy = y[indices]
    count = np.bincount(yy, minlength=4).astype(np.float32)
    assert (count > 0).all()
    class_w = count.sum() / (4 * count)
    if method != 'reference':
        class_w = np.sqrt(class_w)
    sample_w = np.ones(len(indices), dtype=np.float32)
    if method == 'source_group':
        source_count = Counter((int(y[i]), sources[i]) for i in indices)
        group_count = Counter((int(y[i]), sources[i], groups[i]) for i in indices)
        source_n = {c: len({sources[i] for i in indices if y[i] == c}) for c in range(4)}
        for j, i in enumerate(indices):
            c, s, g = int(y[i]), sources[i], groups[i]
            source_factor = np.sqrt(count[c] / (source_n[c] * source_count[c, s]))
            group_factor = 1 / np.sqrt(group_count[c, s, g])
            sample_w[j] = source_factor * group_factor
        for c in range(4):
            mask = yy == c
            sample_w[mask] /= sample_w[mask].mean()
        sample_w = np.clip(sample_w, .5, 2.)
    return class_w.astype(np.float32), sample_w
