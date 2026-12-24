"""Download the five pinned Roboflow YOLO exports."""
import argparse
import os
from getpass import getpass
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/detector_sources.yaml'))
    parser.add_argument('--out', type=Path, default=Path('data/raw/detector'))
    args = parser.parse_args()

    from roboflow import Roboflow

    key = os.environ.get('ROBOFLOW_API_KEY') or getpass('Roboflow API key: ')
    rf = Roboflow(api_key=key)
    for source in yaml.safe_load(args.config.read_text())['sources']:
        project, version = source['project'], source['version']
        dest = args.out / f'rf_{project}'
        stamp = dest / '.source_version'
        if (dest / 'data.yaml').exists():
            if stamp.is_file() and stamp.read_text().strip() == str(version):
                print('Already downloaded:', project, version)
                continue
            raise ValueError(f'Cannot verify dataset version in {dest}; use a clean output directory')
        dest.mkdir(parents=True, exist_ok=True)
        remote = rf.workspace(source['workspace']).project(project)
        remote.version(version).download('yolov8', location=str(dest), overwrite=True)
        assert (dest / 'data.yaml').is_file()
        stamp.write_text(str(version))
        print('Downloaded:', project, version)


if __name__ == '__main__':
    main()
