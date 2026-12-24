"""Run the packaged detector, role solver and delivery classifier."""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
import traceback
from pathlib import Path

from cricket_cv.activity.reference import REV, verify_source
from cricket_cv.files import sha256_file, write_json

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm'}
REQUIRED_OUTPUTS = ('annotated.mp4', 'detections.csv', 'frames.csv',
                    'annotations.json', 'summary.json')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', '--input', dest='video', type=Path, required=True,
                        help='One delivery clip, or a folder of delivery clips')
    parser.add_argument('--out', '--output', dest='out', type=Path,
                        default=Path('outputs/runs'))
    parser.add_argument('--detector', type=Path, default=Path('weights/detector_round1.pt'))
    parser.add_argument('--activity', '--classifier', dest='activity', type=Path,
                        default=Path('weights/activity_classifier.pt'))
    parser.add_argument('--tracker', type=Path, default=Path('configs/bytetrack.yaml'))
    parser.add_argument('--feature-config', type=Path, default=Path('configs/feature_config.json'))
    parser.add_argument('--reference-code', type=Path, default=Path('external/reference'))
    parser.add_argument('--dino-dir', type=Path, default=Path('external/dinov2-small'))
    parser.add_argument('--max-videos', type=int)
    parser.add_argument('--force', action='store_true', help='Ignore completed video cache')
    return parser.parse_args()


def input_videos(path, output, limit):
    if path.is_dir():
        if output.resolve().is_relative_to(path.resolve()):
            raise ValueError('Output directory must be outside the input directory')
        videos = sorted(p for p in path.rglob('*')
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    elif path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
        videos = [path]
    else:
        raise FileNotFoundError(path)
    if limit is not None:
        if limit < 1:
            raise ValueError('--max-videos must be positive')
        videos = videos[:limit]
    if not videos:
        raise ValueError('No videos selected')
    return videos


def run_identity(args):
    config = json.loads(args.feature_config.read_text())
    detector_hash = sha256_file(args.detector)
    if config['detector_sha256'] != detector_hash:
        raise ValueError('Crop detector differs from the checkpoint used for features')
    if not (config['reference_revision'] == REV and config['t'] == 24
            and config['use_signal'] and config['use_crops']):
        raise ValueError('Incompatible feature configuration')
    package = Path(__file__).resolve().parents[1]
    code_hash = hashlib.sha256(''.join(
        sha256_file(p) for p in sorted(package.rglob('*.py'))).encode()).hexdigest()
    return {
        'detector_sha256': detector_hash,
        'classifier_sha256': sha256_file(args.activity),
        'reference_sha256': verify_source(args.reference_code),
        'revision': REV,
        'config_sha256': sha256_file(args.feature_config),
        'tracker_sha256': sha256_file(args.tracker),
        'script_sha256': code_hash,
    }


def cached_summary(folder, signature, force=False):
    marker = folder / 'completed.json'
    if force or not marker.is_file():
        return None
    if not all((folder / name).is_file() and (folder / name).stat().st_size
               for name in REQUIRED_OUTPUTS):
        return None
    try:
        if json.loads(marker.read_text()) == signature:
            return json.loads((folder / 'summary.json').read_text())
    except (OSError, ValueError):
        pass
    return None


def process_video(video, folder, predictor, args, signature):
    from .render import render

    (folder / 'completed.json').unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix='cricket_') as temp:
        work = Path(temp)
        local = work / video.name
        shutil.copy2(video, local)
        start = time.perf_counter()
        prediction = predictor.predict(local)
        summary, frames = render(local, prediction, args.detector, args.tracker, work)
        summary['elapsed_s'] = time.perf_counter() - start
        write_json(work / 'summary.json', summary)
        write_json(work / 'annotations.json', {'summary': summary, 'frames': frames})
        folder.mkdir(parents=True, exist_ok=True)
        for name in REQUIRED_OUTPUTS:
            shutil.copy2(work / name, folder / name)
        write_json(folder / 'completed.json', signature)
    return summary


def main():
    args = parse_args()
    import pandas as pd
    import torch

    from cricket_cv.activity.ensemble import ActivityPredictor

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; select a GPU runtime in Colab')
    if not shutil.which('ffmpeg'):
        raise RuntimeError('ffmpeg not found')
    videos = input_videos(args.video, args.out, args.max_videos)
    identity = run_identity(args)
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, failures = [], []
    predictor = None

    for video in videos:
        video_hash = sha256_file(video)
        folder = args.out / f'{video.stem}_{video_hash[:10]}'
        signature = {**identity, 'input_sha256': video_hash}
        try:
            summary = cached_summary(folder, signature, args.force)
            if summary is None:
                if predictor is None:
                    predictor = ActivityPredictor(args.activity, args.detector,
                                                  args.reference_code, args.dino_dir)
                summary = process_video(video, folder, predictor, args, signature)
            summaries.append({'input_path': str(video), 'output_folder': str(folder), **summary})
            pd.DataFrame(summaries).to_csv(args.out / 'clip_predictions.csv', index=False)
            print(video.name, summary['activity'], f"{summary['activity_confidence']:.1%}")
        except Exception as exc:
            traceback.print_exc()
            failures.append({'video': str(video), 'error': repr(exc)})
        finally:
            torch.cuda.empty_cache()

    pd.DataFrame(failures, columns=['video', 'error']).to_csv(
        args.out / 'failed_videos.csv', index=False)
    write_json(args.out / 'run_summary.json', {
        'completed': len(summaries), 'failed': len(failures),
        'identity': identity, 'unsupported': ['legbye'],
    })
    print(f'Completed {len(summaries)}/{len(videos)}')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
