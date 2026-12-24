"""Create the four-class detector dataset, preserving the original source splits."""
import argparse
from pathlib import Path
import yaml

from cricket_cv.data.yolo import merge_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('data/raw/detector'))
    parser.add_argument('--out', type=Path, default=Path('data/roles'))
    parser.add_argument('--sources', type=Path, default=Path('configs/detector_sources.yaml'))
    parser.add_argument('--map', type=Path, default=Path('configs/label_map.yaml'))
    args = parser.parse_args()
    sources = [args.raw / f"rf_{s['project']}"
               for s in yaml.safe_load(args.sources.read_text())['sources']]
    print(merge_datasets(sources, args.out, yaml.safe_load(args.map.read_text())))


if __name__ == '__main__':
    main()
