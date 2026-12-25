"""Install the scene-only checkpoint and exact metrics from the Colab export."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

METRICS = (
    'variant_comparison.csv', 'per_class_recall.csv', 'subset_comparison.csv',
    'source_comparison.csv', 'checkpoint_replay.csv', 'balanced_comparison.csv',
    'confusion_comparison.png', 'check_summary.json',
)


def install(archive, root):
    if not (root / 'src/cricket_cv/activity/ensemble.py').is_file():
        raise ValueError('Run from the repository root or supply --root')
    with ZipFile(archive) as z:
        names = set(z.namelist())
        summary = json.loads(z.read('check_summary.json'))
        checkpoint = z.read('activity_scene_only.pt')
        if hashlib.sha256(checkpoint).hexdigest() != summary['export_sha256']:
            raise ValueError('Checkpoint hash differs from the verified notebook export')
        expected = dict(model='concat', in_dim=768, t=24, ensemble_size=3,
                        classes=['normal', 'wide', 'four', 'six'],
                        replay_passed=True, training_performed=False, test_clips=188)
        if any(summary.get(k) != v for k, v in expected.items()):
            raise ValueError('Unexpected checkpoint verification metadata')
        files = {'weights/activity_scene_only.pt': checkpoint}
        for name in METRICS:
            if name == 'balanced_comparison.csv' and name not in names:
                continue
            files['outputs/metrics/activity/comparison/' + name] = z.read(name)

    # All required archive entries have been read and checked before copying.
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + '.tmp')
        temp.write_bytes(data)
        temp.replace(path)
        print('Installed', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    install(args.archive, args.root)


if __name__ == '__main__':
    main()
