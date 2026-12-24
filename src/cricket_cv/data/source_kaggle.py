"""Inventory legal balls and wides from the Kaggle folder labels."""
import re

from tqdm.auto import tqdm

from .candidates import VIDEO_EXT, probe
from .outcome_labels import norm


def kaggle_candidates(root, inventory):
    mapping = {'legalballs': 'normal', 'wideballs': 'wide', 'lbw': None, 'noballs': None}
    for path in tqdm(sorted(root.rglob('*')), desc='Kaggle inventory'):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXT:
            continue
        rel = path.relative_to(root)
        labels = [mapping[norm(s)] for s in rel.parts[:-1] if norm(s) in mapping]
        if not labels or not labels[0] or re.search(r'mirr', path.stem, re.I):
            continue
        length = probe(path)
        if length < 1:
            inventory.reject('kaggle', rel, 'short/unreadable')
            continue
        stem = re.sub(r'[^a-z0-9]+', '_', path.stem.lower()).strip('_')
        group = 'kg_' + stem
        # Preserve Kaggle's supplied test split as external.
        forced = any(norm(s) == 'test' for s in rel.parts[:-1])
        inventory.add('kg', path, rel, labels[0], group, 0, length - .05,
                      'folder label (legal mapped to normal)', forced, False, 'filename_proxy')
