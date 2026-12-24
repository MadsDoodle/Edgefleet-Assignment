"""Cut the selected annotated intervals and allocate the original group-wise folds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from cricket_cv.activity.labels import ACTIVITIES
from cricket_cv.data.clips import prepare_clip
from cricket_cv.data.manifest import grouped_folds

MANIFEST_COLUMNS = ['clip_id', 'path', 'label', 'match_id', 'duration_s',
                    'is_replay', 'n_frames', 'force_test']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True,
                        help='selected_clips.csv produced by the collection notebook')
    parser.add_argument('--out', type=Path, default=Path('data'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    from tqdm.auto import tqdm
    args.out.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(args.csv, keep_default_na=False, dtype={'clip_id': str, 'match_id': str})
    assert selected.clip_id.is_unique
    assert selected.clip_id.str.fullmatch(r'[A-Za-z0-9_.-]+').all()
    assert set(selected.label) <= {*ACTIVITIES, 'legbye'}
    if (args.out / 'manifest.csv').exists() or (args.out / 'splits.csv').exists():
        raise ValueError('Canonical manifests already exist; choose a separate output directory')
    records = selected.to_dict('records')

    def prepare(row):
        try:
            return prepare_clip(row, args.out), None
        except Exception as exc:
            return None, {'clip_id': row['clip_id'], 'label': row['label'], 'reason': str(exc)}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(tqdm(executor.map(prepare, records), total=len(records)))
    failed = [error for _, error in results if error is not None]
    rows = [result for result, _ in results if result is not None]
    pd.DataFrame(failed, columns=['clip_id', 'label', 'reason']).to_csv(
        args.out / 'failed_cuts.csv', index=False)
    if not rows:
        raise RuntimeError('No successful preparations; see failed_cuts.csv')

    manifest = pd.DataFrame(rows)
    splits = grouped_folds(rows)
    combined = manifest.merge(splits, on='clip_id', validate='one_to_one')
    assert combined.groupby('match_id').split.nunique().eq(1).all()
    assert combined.loc[combined.force_test.eq(1), 'split'].eq('test').all()
    manifest[MANIFEST_COLUMNS].to_csv(args.out / 'manifest_preview.csv', index=False)
    splits.to_csv(args.out / 'splits_preview.csv', index=False)
    combined.to_csv(args.out / 'provenance.csv', index=False)
    # Keep the existing five-class fold assignment, then reserve leg-byes.
    active = manifest[manifest.label.isin(ACTIVITIES)]
    active_splits = splits[splits.clip_id.isin(active.clip_id)]
    distribution = pd.crosstab(combined.label, combined.split).reindex(
        index=ACTIVITIES, columns=['train', 'val', 'test'], fill_value=0)
    print(distribution)
    manifest.loc[manifest.label.eq('legbye'), MANIFEST_COLUMNS].to_csv(
        args.out / 'legbye_reserved.csv', index=False)
    if failed or not (distribution > 0).all().all():
        raise RuntimeError('Preparation incomplete; see the preview and failure files')
    active[MANIFEST_COLUMNS].to_csv(args.out / 'manifest.csv', index=False)
    active_splits.to_csv(args.out / 'splits.csv', index=False)
    print('Prepared', len(active), 'active delivery clips')


if __name__ == '__main__':
    main()
