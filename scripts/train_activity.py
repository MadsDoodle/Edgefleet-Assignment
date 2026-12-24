"""Select weighting on development folds, then train the three-member gated ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_cv.activity.cache import read_bank
from cricket_cv.activity.labels import ACTIVITIES, DIM, T
from cricket_cv.activity.reference import load_reference
from cricket_cv.activity.weights import STRATEGIES
from cricket_cv.data.manifest import check_feature_identity, read_manifest
from cricket_cv.evaluation.outcomes import prediction_table, scores
from cricket_cv.files import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--features-dir', type=Path, default=Path('features_crops'))
    p.add_argument('--feature-config', type=Path, default=None,
                   help='Original export or the config saved alongside newly extracted features')
    p.add_argument('--reference-code', type=Path, default=Path('external/reference'))
    p.add_argument('--out', type=Path, default=Path('outputs/runs/activity'))
    args = p.parse_args()

    import torch
    from cricket_cv.activity.training import cpu_state, fit, predict

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Use a clean output directory. The original notebooks support checkpoint resumption.')
    config_path = args.feature_config or args.features_dir / 'feature_config.json'
    config = json.loads(config_path.read_text())
    check_feature_identity(config, args.data)
    man = read_manifest(args.data)
    X = read_bank(man, args.features_dir)
    y = man.label.map({c: i for i, c in enumerate(ACTIVITIES)}).to_numpy(dtype=np.int64)
    groups = man.match_id.to_numpy()
    sources = man.clip_id.str.split('_', n=1).str[0].to_numpy()
    folds = man.fold.to_numpy()
    dev, test = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
    assert not man.iloc[dev].force_test.any()
    assert set(groups[dev]).isdisjoint(groups[test])
    build_model = load_reference(args.reference_code)

    metrics_dir = args.out / 'metrics'
    checkpoint_dir = args.out / 'checkpoints'
    weights_dir = args.out / 'weights'
    for folder in (metrics_dir, checkpoint_dir, weights_dir):
        folder.mkdir(parents=True, exist_ok=True)
    write_json(args.out / 'feature_config.json', config)
    rank, fold_scores = [], []

    for method in STRATEGIES:
        oof = np.full((len(man), 4), np.nan, dtype=np.float32)
        for fold in (1, 2, 3, 4):
            train = dev[folds[dev] != fold]
            val = dev[folds[dev] == fold]
            assert set(groups[train]).isdisjoint(groups[val])
            model, losses = fit(build_model, X, y, sources, groups, train, method, fold)
            oof[val] = predict(model, X, val)
            torch.save({'state_dict': cpu_state(model), 'seed': fold, 'indices': train.tolist(),
                        'method': method, 'losses': losses},
                       checkpoint_dir / f'dev_fold{fold}_{method}_seed{fold}.pt')
            r = scores(y[val], oof[val].argmax(1))
            fold_scores.append({'strategy': method, 'fold': fold, 'n_train': len(train),
                                'n_val': len(val), 'accuracy': r['accuracy'], 'macro_f1': r['macro_f1']})
            del model
            torch.cuda.empty_cache()
        assert np.isfinite(oof[dev]).all() and np.isnan(oof[test]).all()
        report = scores(y[dev], oof[dev].argmax(1))
        rank.append({'strategy': method, 'accuracy': report['accuracy'], 'macro_f1': report['macro_f1']})
        prediction_table(man, dev, oof[dev]).to_csv(metrics_dir / f'dev_{method}_predictions.csv', index=False)
        write_json(metrics_dir / f'dev_{method}_report.json', report)

    ranked = sorted(rank, key=lambda r: (-r['macro_f1'], -r['accuracy'], STRATEGIES.index(r['strategy'])))
    winner = ranked[0]['strategy']
    pd.DataFrame(ranked).to_csv(metrics_dir / 'development_strategy_comparison.csv', index=False)
    pd.DataFrame(fold_scores).to_csv(metrics_dir / 'development_fold_scores.csv', index=False)
    write_json(args.out / 'selected_strategy.json', {'strategy': winner, 'scores': ranked})

    states, probabilities = [], []
    for seed in (0, 100, 200):
        model, _ = fit(build_model, X, y, sources, groups, dev, winner, seed)
        states.append(cpu_state(model))
        probabilities.append(predict(model, X, test))
        del model
        torch.cuda.empty_cache()
    torch.save({'state_dicts': states, 'model': 'gated', 'in_dim': DIM, 't': T,
                'classes': ACTIVITIES, 'use_signal': True, 'use_crops': True},
               weights_dir / 'activity_classifier.pt')
    probabilities = np.mean(probabilities, axis=0)
    prediction_table(man, test, probabilities).to_csv(metrics_dir / 'test_predictions.csv', index=False)
    report = scores(y[test], probabilities.argmax(1))
    write_json(metrics_dir / 'test_report.json', report)
    print('Selected:', winner, 'Held-out accuracy:', report['accuracy'], 'Macro-F1:', report['macro_f1'])


if __name__ == '__main__':
    main()
