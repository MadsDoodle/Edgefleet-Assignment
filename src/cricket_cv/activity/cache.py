"""Read and write the original float16 per-clip feature arrays."""
import os

import numpy as np

from .labels import DIM, SHORT_VIEWS, T, VIEWS


def expected_shape(duration):
    return VIEWS + (SHORT_VIEWS if duration > 5 else 0), T, DIM


def valid_feature(path, duration):
    try:
        a = np.load(path, allow_pickle=False)
        return a.shape == expected_shape(duration) and a.dtype == np.float16 and np.isfinite(a).all()
    except (OSError, ValueError, EOFError):
        return False


def read_bank(manifest, folder):
    bank = []
    for row in manifest.itertuples():
        path = folder / f'{row.clip_id}.npy'
        if not valid_feature(path, row.duration_s):
            raise ValueError(f'Missing or invalid feature cache: {path}')
        bank.append(np.load(path, allow_pickle=False).astype(np.float32))
    return bank


def save_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        np.save(f, array)
    os.replace(temp, path)
