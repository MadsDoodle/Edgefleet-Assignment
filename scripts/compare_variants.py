"""Compare the four saved activity prediction tables on the same holdout."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

CLASSES = ['normal', 'wide', 'four', 'six']
VARIANTS = {
    'deployed_gated': 'generalization/metrics/test_predictions.csv',
    'scene_only': 'ablation/metrics/scene_only/test_predictions.csv',
    'scene_pose': 'ablation/metrics/scene_pose/test_predictions.csv',
    'gated_closeups': 'ablation/metrics/gated_closeups/test_predictions.csv',
}


def load_predictions(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'Empty prediction table: {path}')
    cols = ['p_' + c for c in CLASSES]
    if not set(cols) <= rows[0].keys():
        cols = CLASSES
    ids = [r['clip_id'] for r in rows]
    if any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f'Missing or duplicate clip ID: {path}')
    labels = np.array([CLASSES.index(r['label']) for r in rows])
    probs = np.array([[float(r[c]) for c in cols] for r in rows])
    if (not np.isfinite(probs).all() or (probs < 0).any()
            or (probs > 1).any() or not np.allclose(probs.sum(1), 1, atol=1e-4, rtol=0)):
        raise ValueError(f'Invalid probability rows: {path}')
    if 'split' in rows[0] and any(r['split'] != 'test' for r in rows):
        raise ValueError(f'Non-test predictions: {path}')
    if 'fold' in rows[0] and any(int(r['fold']) != 0 for r in rows):
        raise ValueError(f'Non-holdout fold: {path}')
    if 'predicted' in rows[0]:
        pred = np.array([CLASSES.index(r['predicted']) for r in rows])
        if not np.allclose(probs[np.arange(len(rows)), pred], probs.max(1), atol=1e-6, rtol=0):
            raise ValueError(f'Predicted labels disagree with probabilities: {path}')
    else:
        pred = probs.argmax(1)
    return ids, labels, pred


def metrics(truth, pred):
    p, r, f, _ = precision_recall_fscore_support(
        truth, pred, labels=range(4), average='macro', zero_division=0)
    _, recalls, _, _ = precision_recall_fscore_support(
        truth, pred, labels=range(4), average=None, zero_division=0)
    return dict(n=len(truth), correct=int((truth == pred).sum()),
                accuracy=accuracy_score(truth, pred), macro_precision=p,
                macro_recall=r, macro_f1=f, normal_recall=recalls[0])


def compare(root):
    results = []
    reference_ids = reference_y = None
    base = root / 'outputs/metrics/activity'
    for name, relative in VARIANTS.items():
        ids, y, pred = load_predictions(base / relative)
        if len(ids) != 188:
            raise ValueError(f'{name}: expected 188 held-out clips, got {len(ids)}')
        if reference_ids is None:
            reference_ids, reference_y = ids, y
            if np.bincount(y, minlength=4).tolist() != [103, 13, 45, 27]:
                raise ValueError('Unexpected original holdout class distribution')
        if set(ids) != set(reference_ids):
            raise ValueError(f'{name}: different test clip IDs')
        lookup = {clip_id: i for i, clip_id in enumerate(ids)}
        index = [lookup[clip_id] for clip_id in reference_ids]
        if not np.array_equal(y[index], reference_y):
            raise ValueError(f'{name}: ground truth differs')
        results.append(dict(model=name, **metrics(reference_y, pred[index])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, help='Optional recomputed CSV destination')
    args = parser.parse_args()
    rows = compare(args.root)
    print(f"{'model':<21}{'correct':>8}{'accuracy':>11}{'macro-F1':>11}{'normal recall':>16}")
    for row in rows:
        print(f"{row['model']:<21}{row['correct']:>8d}{row['accuracy']:>11.4f}"
              f"{row['macro_f1']:>11.4f}{row['normal_recall']:>16.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Retrospective comparison on the previously inspected holdout; not a fresh test.')


if __name__ == '__main__':
    main()
