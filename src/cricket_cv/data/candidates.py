"""Source-level interval records, file lookup and provenance."""
from collections import defaultdict
import hashlib
from pathlib import Path

from .clips import duration

VIDEO_EXT = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.mpg', '.mpeg'}
CLASSES = ['normal', 'wide', 'legbye', 'four', 'six']


def stable_id(source, relative, start, end):
    identifier = hashlib.sha256(f'{relative}|{start:.3f}|{end:.3f}'.encode()).hexdigest()[:14]
    return f'{source}_{identifier}'


def probe(path):
    try:
        return duration(path)
    except Exception:
        return 0.


def file_index(root):
    files = defaultdict(list)
    for path in root.rglob('*'):
        if path.is_file() and path.suffix.lower() in VIDEO_EXT:
            files[path.name].append(path)
    return files


def lookup(index, filename):
    options = index.get(Path(filename).name, [])
    return options[0] if len(options) == 1 else None


class CandidateInventory:
    def __init__(self):
        self.rows = []
        self.rejects = []

    def add(self, source, path, relative, label, group, start, end, notes='',
            force_test=False, review_required=False, group_quality='unknown'):
        if label not in CLASSES or end - start < .9 or start < 0 or not Path(path).is_file():
            return
        self.rows.append({
            'clip_id': stable_id(source, relative, start, end),
            'source': source, 'source_file': str(path), 'source_ref': str(relative),
            'match_id': group, 'group_quality': group_quality,
            'start_time': round(start, 3), 'end_time': round(end, 3),
            'label': label, 'notes': notes, 'force_test': int(force_test),
            'review_required': int(review_required),
        })

    def reject(self, source, item, reason):
        self.rejects.append({'source': source, 'item': str(item), 'reason': str(reason)[:400]})
