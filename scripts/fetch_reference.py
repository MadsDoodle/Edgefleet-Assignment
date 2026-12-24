"""Restore the exact upstream source revision used by the existing checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

from cricket_cv.activity.reference import REV

REPO = 'shivam-git-acc/cricket-activity'


def git_blob_sha(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('configs/source_manifest.json'))
    p.add_argument('--dest', type=Path, default=Path('external/reference'))
    args = p.parse_args()

    import requests
    manifest = args.manifest
    if not manifest.exists():
        raise FileNotFoundError('Export source_manifest.json from Drive first')
    entries = json.loads(manifest.read_text())
    assert {'src/activity/features.py', 'src/activity/model.py'} <= {e['path'] for e in entries}
    args.dest.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        rel = Path(entry['path'])
        assert rel.parts[0] == 'src' and '..' not in rel.parts and rel.suffix == '.py'
        target = args.dest / rel
        if target.is_file() and git_blob_sha(target.read_bytes()) == entry['sha']:
            continue
        response = requests.get(f'https://raw.githubusercontent.com/{REPO}/{REV}/{quote(entry["path"])}',
                                timeout=60)
        response.raise_for_status()
        assert git_blob_sha(response.content) == entry['sha'], rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.content)
    (args.dest / 'source_manifest.json').write_bytes(manifest.read_bytes())
    print('Verified upstream sources:', args.dest)


if __name__ == '__main__':
    main()
