"""Collect annotated candidate intervals from the three original dataset sources."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from cricket_cv.data.candidates import CandidateInventory

REVIEW_COLUMNS = ['clip_id', 'decision', 'reviewed_label', 'new_start_s', 'new_end_s']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/delivery_sources.yaml'))
    p.add_argument('--out', type=Path, default=Path('data/collection'))
    p.add_argument('--kaggle', type=Path, help='Use an existing downloaded dataset')
    p.add_argument('--cricbench', type=Path)
    p.add_argument('--delivery', type=Path)
    args = p.parse_args()

    import kagglehub
    from huggingface_hub import snapshot_download
    from cricket_cv.data.source_kaggle import kaggle_candidates
    from cricket_cv.data.source_cricbench import cricbench_candidates
    from cricket_cv.data.source_delivery import delivery_candidates

    config = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [('kaggle', kaggle_candidates), ('cricbench', cricbench_candidates),
               ('delivery', delivery_candidates)]
    inventory = CandidateInventory()
    status = []
    for name, load in sources:
        source = config[name]
        root = getattr(args, name)
        if root is None:
            if name == 'kaggle':
                root = Path(kagglehub.dataset_download(source['repo'] + '/versions/' + str(source['version'])))
            else:
                root = Path(snapshot_download(repo_id=source['repo'], repo_type='dataset',
                                             revision=source['revision'],
                                             local_dir=str(args.out / 'raw' / name)))
        if not root.is_dir():
            raise FileNotFoundError(root)
        status.append({'source': name, 'status': 'available', 'path': str(root),
                       'revision': source.get('revision', source.get('version')), 'repo': source['repo']})
        load(root, inventory)

    candidates = pd.DataFrame(inventory.rows)
    assert not candidates.empty and candidates.clip_id.is_unique
    candidates.to_csv(args.out / 'candidates.csv', index=False)
    pd.DataFrame(status).to_csv(args.out / 'source_status.csv', index=False)
    pd.DataFrame(inventory.rejects, columns=['source', 'item', 'reason']).to_csv(
        args.out / 'rejected_sources.csv', index=False)
    review = args.out / 'candidate_review.csv'
    prior = pd.read_csv(review, dtype=str, keep_default_na=False) if review.exists() else pd.DataFrame(columns=REVIEW_COLUMNS)
    assert prior.clip_id.is_unique
    table = candidates[['clip_id', 'source', 'source_ref', 'label', 'review_required',
                        'start_time', 'end_time']].merge(prior[REVIEW_COLUMNS], on='clip_id',
                                                       how='left', validate='one_to_one')
    table.fillna('').to_csv(review, index=False)
    print(pd.crosstab(candidates.source, candidates.label))
    print('Review candidates before selection; optional contact sheets are in notebook 03.')


if __name__ == '__main__':
    main()
