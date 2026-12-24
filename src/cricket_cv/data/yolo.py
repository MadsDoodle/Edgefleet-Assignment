"""Preserve source splits while remapping all detector annotations."""
from collections import Counter
from pathlib import Path
import shutil

import pandas as pd
import yaml

SPLITS = {'train': 'train', 'valid': 'val', 'val': 'val', 'test': 'test'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def normalize(name):
    return str(name).strip().lower().replace(' ', '_')


def class_names(root):
    names = yaml.safe_load((root / 'data.yaml').read_text())['names']
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [normalize(name) for name in names]


def source_images(root):
    for folder in sorted(root.iterdir()):
        if folder.name not in SPLITS or not (folder / 'images').is_dir():
            continue
        for image in sorted((folder / 'images').iterdir()):
            if image.suffix.lower() in IMAGE_EXTENSIONS:
                yield SPLITS[folder.name], image, folder / 'labels' / f'{image.stem}.txt'


def convert_labels(label_path, source_names, class_map, class_ids):
    target_ids = {i: class_ids[class_map[name]]
                  for i, name in enumerate(source_names) if name in class_map}
    converted = []
    if not label_path.exists():
        return converted
    for line in label_path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        original_id = int(float(fields[0]))
        if original_id not in target_ids:
            continue
        coords = [float(v) for v in fields[1:]]
        if len(fields) > 5:
            xs, ys = coords[::2], coords[1::2]
            left, right = min(xs), max(xs)
            top, bottom = min(ys), max(ys)
            coords = [(left + right) / 2, (top + bottom) / 2, right - left, bottom - top]
        converted.append((target_ids[original_id], coords[:4]))
    return converted


def merge_datasets(sources, output, mapping):
    classes = mapping['classes']
    ids = {name: i for i, name in enumerate(classes)}
    class_map = {alias: target for target, aliases in mapping['aliases'].items()
                 for alias in aliases}
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'{output} is not empty; use a clean destination')
    output.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    inventory, mappings = [], []
    for source in sources:
        names = class_names(source)
        for i, name in enumerate(names):
            mappings.append({'source': source.name, 'original_id': i, 'original_name': name,
                             'mapped_class': class_map.get(name, 'DROP')})
        counts = Counter()
        for split, image, label in source_images(source):
            image_dir = output / split / 'images'
            label_dir = output / split / 'labels'
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            stem = f'{source.name}__{image.stem}'
            image_dest = image_dir / f'{stem}{image.suffix.lower()}'
            label_dest = label_dir / f'{stem}.txt'
            assert not image_dest.exists() and not label_dest.exists(), stem
            rows = convert_labels(label, names, class_map, ids)
            shutil.copy2(image, image_dest)
            label_dest.write_text('\n'.join(
                f'{cls} ' + ' '.join(f'{v:.6f}' for v in box) for cls, box in rows))
            counts[split] += 1
            stats[split, 'images'] += 1
            stats[split, 'empty_labels'] += int(not rows)
            for cls, _ in rows:
                stats[split, classes[cls]] += 1
        inventory.append({'source': source.name, **{s: counts[s] for s in ('train', 'val', 'test')}})
    for split in ('train', 'val', 'test'):
        if not stats[split, 'images']:
            raise ValueError(f'No {split} images')
    data = {'path': str(output), 'train': 'train/images', 'val': 'val/images',
            'test': 'test/images', 'names': dict(enumerate(classes))}
    (output / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    pd.DataFrame(inventory).to_csv(output / 'raw_image_counts.csv', index=False)
    pd.DataFrame(mappings).to_csv(output / 'class_mapping.csv', index=False)
    summary = pd.DataFrame({s: {c: stats[s, c] for c in ('images', *classes, 'empty_labels')}
                            for s in ('train', 'val', 'test')}).T
    summary.to_csv(output / 'merged_counts.csv', index_label='split')
    return summary
