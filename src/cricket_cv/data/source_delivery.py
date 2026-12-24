"""Read delivery outcomes and preserve team-pair grouping."""
import json

from tqdm.auto import tqdm

from .candidates import file_index, lookup, probe
from .outcome_labels import as_dict, clean, delivery_label, norm
from .pitch_views import deliveries, shot_timeline


def delivery_candidates(root, inventory):
    index = file_index(root)
    for split in ('train', 'val', 'test'):
        table = root / f'{split}.jsonl'
        if not table.is_file():
            inventory.reject('delivery', table, 'missing split metadata')
            continue
        for line in tqdm(table.read_text().splitlines(), desc='Delivery ' + split):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            response = as_dict(row.get('response'))
            label = delivery_label(response)
            name = clean(row.get('video'))
            path = lookup(index, name)
            if not label or path is None:
                inventory.reject('delivery', name, 'unsupported outcome or missing file')
                continue
            length = probe(path)
            if length < 1:
                continue
            pair = sorted([norm(response.get('batting_team', '')),
                           norm(response.get('bowling_team', ''))])
            if all(x and x not in ('unknown', 'none', 'null') for x in pair):
                group, quality = 'cd_teams_' + '_'.join(pair), 'team_pair_proxy'
            else:
                group, quality = 'cd_unknown_match', 'unknown_conservative_group'
            start, end = 0, length - .05
            if length > 12.5:
                windows = deliveries(*shot_timeline(path))
                if windows:
                    start, end = windows[0]
            outcome = clean(response.get('outcome', row.get('desired_response')))[:120]
            notes = f'source split={split}; dataset outcome: {outcome}'
            required = label != 'normal' or length > 12.5
            inventory.add('cd', path, name, label, group, start, end, notes, False, required, quality)
