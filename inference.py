"""Convenience entry point for running inference from a repository checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from cricket_cv.pipeline.run import main

if __name__ == '__main__':
    raise SystemExit(main())
