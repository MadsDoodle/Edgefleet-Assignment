"""Apply review decisions and reproduce the original deduplicated clip selection."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from cricket_cv.data.candidates import CLASSES, probe
from cricket_cv.data.selection import deduplicate, select_by_source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection', type=Path, default=Path('data/collection'))
    p.add_argument('--config', type=Path, default=Path('configs/delivery_sources.yaml'))
    p.add_argument('--trust-source-labels', action='store_true',
                   help='Match the actual experiment: retain unreviewed source annotations')
    args = p.parse_args()
    root = args.collection
    candidates = pd.read_csv(root / 'candidates.csv', keep_default_na=False)
    reviews = pd.read_csv(root / 'candidate_review.csv', dtype=str, keep_default_na=False)
    columns = ['clip_id', 'decision', 'reviewed_label', 'new_start_s', 'new_end_s']
    assert set(reviews.decision) <= {'', 'accept', 'drop', 'relabel'}
    if args.trust_source_labels:
        candidates['review_required'] = 0
        candidates['notes'] += ' | source annotations trusted; no manual verification'
    merged = candidates.merge(reviews[columns], on='clip_id', how='left', validate='one_to_one').fillna('')
    overrides = {}
    if (root / 'match_overrides.csv').is_file():
        table = pd.read_csv(root / 'match_overrides.csv', dtype=str, keep_default_na=False)
        assert table.clip_id.is_unique
        overrides = {r.clip_id: r.actual_match_id for r in table.itertuples() if r.actual_match_id.strip()}

    approved, pending, rejected = [], [], []
    for row in merged.to_dict('records'):
        decision = row['decision']
        if decision == 'drop':
            continue
        if row['review_required'] and decision not in ('accept', 'relabel'):
            pending.append(row)
            continue
        if decision == 'relabel':
            assert row['reviewed_label'] in CLASSES
            row['label'] = row['reviewed_label']
        if decision in ('accept', 'relabel'):
            if row['new_start_s'] != '':
                row['start_time'] = float(row['new_start_s'])
            if row['new_end_s'] != '':
                row['end_time'] = float(row['new_end_s'])
        if not 0 <= row['start_time'] < row['end_time'] <= probe(row['source_file']) + .15:
            rejected.append({'clip_id': row['clip_id'], 'reason': 'invalid reviewed interval'})
            continue
        if row['clip_id'] in overrides:
            row['match_id'] = overrides[row['clip_id']]
            row['group_quality'] = 'user_match'
        approved.append(row)

    kept, duplicates, bad = deduplicate(approved)
    targets = yaml.safe_load(args.config.read_text())['targets']
    selected = select_by_source(kept, targets)
    pd.DataFrame(duplicates, columns=['removed', 'kept', 'label', 'kept_label']).to_csv(root / 'duplicates.csv', index=False)
    pd.DataFrame(pending, columns=list(merged.columns)).to_csv(root / 'pending_reviews.csv', index=False)
    pd.DataFrame(rejected + bad, columns=['clip_id', 'reason']).to_csv(root / 'selection_rejections.csv', index=False)
    pd.DataFrame(selected, columns=list(merged.columns)).to_csv(root / 'selected_clips.csv', index=False)
    print(pd.Series([r['label'] for r in selected]).value_counts())
    print('Selected:', len(selected), '| Pending reviews:', len(pending), '| Duplicates:', len(duplicates))


if __name__ == '__main__':
    main()
