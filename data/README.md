# Data

Created by the artifact export or collection notebook:

- `selected_clips.csv`: selected source intervals (400 clips).
- `manifest.csv` and `splits.csv`: canonical 397-clip, four-class classifier dataset.
- `manifest_preview.csv` and `splits_preview.csv`: original five-outcome preparation.
- `provenance.csv`: source and interval information, including proxy match grouping.
- `legbye_reserved.csv`: three reserved clips (not training input).

The `path` column is relative to the Phase 3 data root. Raw videos and extracted frames are intentionally ignored. See [sources and split details](../docs/dataset_documentation.md).
