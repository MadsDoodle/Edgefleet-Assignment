"""Collect verified CricBench outcomes; hold out the source match."""
import pandas as pd
from tqdm.auto import tqdm

from .candidates import file_index, lookup, probe
from .outcome_labels import as_dict, clean, cric_label
from .pitch_views import deliveries, shot_timeline


def cricbench_candidates(root, inventory):
    index = file_index(root)
    files = sorted((root / 'data').glob('*.jsonl'))
    if not files:
        inventory.reject('cricbench', 'jsonl', 'No annotated JSONL files found')
    required = {'clip_id', 'boundary', 'delivery_validity', 'extras_type', 'wicket', 'verified'}
    for table in files:
        try:
            frame = pd.read_json(table, lines=True)
        except Exception as exc:
            inventory.reject('cricbench', table, exc)
            continue
        if not required.issubset(frame.columns):
            inventory.reject('cricbench', table, 'unexpected schema')
            continue
        for row in tqdm(frame.to_dict('records'), desc=table.name):
            label = cric_label(row)
            flags = as_dict(row['verified'])
            checked = all(str(flags.get(field, False)).lower() in ('true', '1')
                          for field in ('boundary', 'delivery_validity', 'extras_type', 'wicket'))
            path = lookup(index, clean(row['clip_id']))
            if not label or not checked or path is None:
                inventory.reject('cricbench', row['clip_id'], 'unsupported/unverified outcome or missing file')
                continue
            length = probe(path)
            if length < 1:
                continue
            start, end = 0, length - .05
            needs_review = length > 12.5
            if needs_review:
                windows = deliveries(*shot_timeline(path))
                if windows:
                    start, end = windows[0]
            notes = ('verified structured outcome; long trim requires review' if needs_review
                     else 'verified structured outcome')
            inventory.add('cb', path, row['clip_id'], label, 'cricbench_single_match',
                          start, end, notes, True, needs_review, 'known_match')
