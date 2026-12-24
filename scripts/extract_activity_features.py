"""Cache gated close-up features for all clips using the trained detector."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from cricket_cv.activity.cache import expected_shape, save_array, valid_feature
from cricket_cv.activity.features import encode_views, training_views
from cricket_cv.activity.labels import DIM, SHORT_VIEWS, T, VIEWS
from cricket_cv.activity.reference import REV, load_reference
from cricket_cv.data.manifest import check_feature_identity, read_manifest
from cricket_cv.files import sha256_file, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--crop-detector', type=Path, default=Path('weights/detector_round1.pt'))
    p.add_argument('--features-dir', type=Path, default=Path('features_crops'))
    p.add_argument('--reference-code', type=Path, default=Path('external/reference'))
    p.add_argument('--dino-dir', type=Path, default=Path('external/dinov2-small'))
    args = p.parse_args()

    from tqdm.auto import tqdm

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA GPU')
    manifest = read_manifest(args.data)
    config = {
        'reference_revision': REV, 'manifest_sha256': sha256_file(args.data / 'manifest.csv'),
        'splits_sha256': sha256_file(args.data / 'splits.csv'),
        'detector_sha256': sha256_file(args.crop_detector), 't': T, 'views': VIEWS,
        'short_views': SHORT_VIEWS, 'seed': 0, 'use_signal': True, 'use_crops': True,
        'clip_files': [[r.clip_id, (args.data / r.path).stat().st_size,
                        (args.data / r.path).stat().st_mtime_ns] for r in manifest.itertuples()],
    }
    args.features_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.features_dir / 'feature_config.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        check_feature_identity(previous, args.data, args.crop_detector)
        if previous != config:
            raise ValueError('Clip files or feature configuration changed; choose a new cache directory')
    elif any(args.features_dir.glob('*.npy')):
        raise ValueError('Unverified existing cache; use a fresh directory or the original Phase 4 notebook')
    write_json(config_path, config)
    features, _ = load_reference(args.reference_code, args.dino_dir)
    featurizer = features.ClipFeaturizer(t=T, use_signal=True, crop_detector=str(args.crop_detector))
    assert featurizer.dim == DIM
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory(prefix='features_') as temp:
        for row in tqdm(manifest.itertuples(), total=len(manifest), desc='Scene, pose and close-ups'):
            dst = args.features_dir / f'{row.clip_id}.npy'
            cached = valid_feature(dst, row.duration_s)
            source = args.data / row.path
            local = Path(temp) / (row.clip_id + source.suffix)
            try:
                if cached:
                    n = 1  # Advance the same random draws as the original notebook.
                else:
                    shutil.copy2(source, local)
                    n, _ = features.video_meta(str(local))
                    assert n > 0, row.clip_id
                picks = training_views(features, n, row.duration_s, rng)
                if not cached:
                    values = encode_views(features, featurizer, local, picks)
                    assert values.shape == expected_shape(row.duration_s)
                    save_array(dst, values)
            finally:
                local.unlink(missing_ok=True)
    write_json(args.features_dir / '_meta.json', {
        'dim': DIM, 't': T, 'views': VIEWS, 'use_signal': True, 'use_crops': True})
    print('Features saved:', len(manifest))


if __name__ == '__main__':
    main()
