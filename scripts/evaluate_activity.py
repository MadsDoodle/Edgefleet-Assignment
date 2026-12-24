"""Recompute metrics from a saved prediction table; no inference or training."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_cv.activity.labels import ACTIVITIES
from cricket_cv.evaluation.outcomes import boundary_scores, scores, selective_scores
from cricket_cv.files import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threshold', type=float, default=.70)
    p.add_argument('--method', default='selected_protocol', help='For Phase 6B cached prediction tables')
    p.add_argument('--selection', type=Path, help='Optional locked selection CSV of clip IDs')
    args = p.parse_args()
    frame = pd.read_csv(args.predictions)
    if 'method' in frame:
        frame = frame.loc[frame.method.eq(args.method)].copy()
    if args.selection is not None:
        ids = pd.read_csv(args.selection, dtype={'clip_id': str}).clip_id
        frame = frame[frame.clip_id.isin(ids)]
        assert set(frame.clip_id) == set(ids)
    assert frame.clip_id.is_unique and set(frame.label) <= set(ACTIVITIES)
    assert len(frame) > 0
    truth = frame.label.map({c: i for i, c in enumerate(ACTIVITIES)}).to_numpy()
    columns = ['p_' + c for c in ACTIVITIES]
    if not set(columns) <= set(frame.columns):
        columns = ACTIVITIES
    probs = frame[columns].to_numpy(float)
    assert np.isfinite(probs).all() and (probs >= 0).all()
    assert np.allclose(probs.sum(axis=1), 1., atol=1e-4)
    result = {'four_class': scores(truth, probs.argmax(1)),
              'boundary': boundary_scores(truth, probs),
              'selective': selective_scores(truth, probs, args.threshold)}
    write_json(args.out, result)
    print('Saved metrics:', args.out)


if __name__ == '__main__':
    main()
