"""Delivery manifest validation and the original group-aware fold allocation."""
from collections import Counter, defaultdict
import random

import numpy as np
import pandas as pd

from cricket_cv.activity.labels import ACTIVITIES
from cricket_cv.files import sha256_file


def grouped_folds(rows, k=5, seed=42):
    forced_matches = {r['match_id'] for r in rows if r['force_test']}
    by_match = defaultdict(Counter)
    for r in rows:
        if r['match_id'] not in forced_matches:
            by_match[r['match_id']][r['label']] += 1
    matches = list(by_match)
    random.Random(seed).shuffle(matches)
    matches.sort(key=lambda m: -sum(by_match[m].values()))
    counts = [Counter() for _ in range(k)]
    match_fold = {}
    for match in matches:
        fold = min(range(k), key=lambda i: sum(v*v for v in (counts[i]+by_match[match]).values()))
        match_fold[match] = fold
        counts[fold] += by_match[match]
    result = []
    for row in rows:
        fold = 0 if row['match_id'] in forced_matches else match_fold[row['match_id']]
        split = 'test' if fold == 0 else 'val' if fold == 1 else 'train'
        result.append({'clip_id': row['clip_id'], 'fold': fold, 'split': split})
    return pd.DataFrame(result, columns=['clip_id', 'fold', 'split'])


def read_manifest(folder):
    manifest = pd.read_csv(folder / 'manifest.csv', dtype={'clip_id': str, 'match_id': str})
    splits = pd.read_csv(folder / 'splits.csv', dtype={'clip_id': str})
    assert manifest.clip_id.is_unique and splits.clip_id.is_unique
    assert set(manifest.clip_id) == set(splits.clip_id)
    man = manifest.merge(splits[['clip_id', 'fold', 'split']], on='clip_id', validate='one_to_one')
    assert man.clip_id.str.fullmatch(r'[A-Za-z0-9_.-]+').all()
    assert man.match_id.notna().all() and set(man.label) == set(ACTIVITIES)
    man['fold'] = pd.to_numeric(man.fold, errors='raise').astype(int)
    man['force_test'] = pd.to_numeric(man.force_test, errors='raise').astype(int)
    assert set(man.fold) == set(range(5)) and set(man.force_test) <= {0, 1}
    assert man.groupby('match_id').fold.nunique().eq(1).all()
    assert man.loc[man.force_test.eq(1), 'fold'].eq(0).all()
    assert man.split.eq(man.fold.map(lambda f: 'test' if f == 0 else 'val' if f == 1 else 'train')).all()
    assert np.isfinite(man.duration_s).all() and man.duration_s.gt(0).all()
    return man


def check_feature_identity(config, folder, detector=None):
    for field, name in [('manifest_sha256', 'manifest.csv'), ('splits_sha256', 'splits.csv')]:
        if config[field] != sha256_file(folder / name):
            raise ValueError(f'{name} does not match the feature configuration')
    if detector is not None and config['detector_sha256'] != sha256_file(detector):
        raise ValueError('Detector does not match the feature configuration')
