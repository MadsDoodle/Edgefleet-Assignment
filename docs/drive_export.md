# Complete the submission from Drive

No retraining is required. Open [09_export_artifacts.ipynb](../notebooks/09_export_artifacts.ipynb) in Colab and run it on a CPU runtime. It uses the original run folders and produces:

```text
/content/drive/MyDrive/EdgeFleet-Cricket-Final/reference_baseline/
    submission_exports/edgefleet_cricket_artifacts.zip
```

Download the ZIP and extract it into the **same parent directory** as the source archive. Both have the top-level folder `edgefleet-cricket/`. Merge the folders, do not nest them. The source archive already contains notebooks and four demo videos extracted from the evaluation notebook; the export adds the real model and annotation files (and replaces demo videos with their original saved copies).

The exporter writes `outputs/metrics/export_inventory.json` with the copied paths, sizes and SHA-256 hashes. Fix any missing mandatory files before submission. Optional absent files are reported rather than invented. Do not push raw footage/caches or credentials. Check the inventory and any absolute source paths before publishing.

## Source paths and destinations

All paths in the first column are relative to `/content/drive/MyDrive/EdgeFleet-Cricket-Final/reference_baseline/`.

| Source | Repository destination |
| --- | --- |
| `phase1/export/weights/detector_round1.pt` | `weights/detector_round1.pt` |
| `phase4b/6a53a72b80a11b2d/weights/activity_classifier.pt` | `weights/activity_classifier.pt` |
| `phase4/four_class_video_baseline/caff0ddbc5df9950/outputs/weights/activity_classifier.pt` | `weights/activity_baseline_phase4.pt` |
| `phase4/four_class_video_baseline/caff0ddbc5df9950/feature_config.json` | `configs/feature_config.json` |
| `phase4/reference_source/dd447f70ba68f49b2247576ea266b0a8116a7acb/source_manifest.json` | `configs/source_manifest.json` |
| `phase1/export/` (metrics and evaluation plots) | `outputs/metrics/detector/` |
| `phase2/outputs_40/` (metrics) | `outputs/metrics/tracking/` |
| `phase3/independent/` (dataset metrics) | `outputs/metrics/dataset/` |
| `phase3/independent/selected_clips.csv` | `data/selected_clips.csv` |
| `phase3/independent/data/` (manifest, split, provenance and reserved metadata) | `data/` |
| `phase4/four_class_video_baseline/caff0ddbc5df9950/outputs/metrics/` | `outputs/metrics/activity/baseline/metrics/` |
| `phase4b/6a53a72b80a11b2d/metrics/` | `outputs/metrics/activity/generalization/metrics/` |
| `phase4c/eb6eb2bf6e770a13/metrics/` | `outputs/metrics/activity/ablation/metrics/` |
| `final_integration/outputs/phase4b/heldout_demo/` (summary) | `outputs/metrics/integration/` |
| `phase6b/` (locked selection, metrics, review) | `outputs/metrics/extended/` |
| `phase6b/render_cached_v1/<clip_id>/` (first fixed clip per class) | `outputs/demo/<normal,wide,four,six>/` |

The optional 52 sets of structured annotations go under `outputs/metrics/extended/per_clip/`. Set `all_annotations=False` in the export cell to omit these and keep the ZIP smaller; the four demo annotation sets are still copied.

## One-video Colab test

After extracting both archives to a folder on Drive, select an L4/A100 GPU and run:

```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import os, subprocess, sys

repo = Path('/content/drive/MyDrive/edgefleet-cricket')
base = Path('/content/drive/MyDrive/EdgeFleet-Cricket-Final/reference_baseline')
os.chdir(repo)
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.'])

code = base / 'phase4/reference_source/dd447f70ba68f49b2247576ea266b0a8116a7acb'
subprocess.check_call([
    sys.executable, 'inference.py',
    '--video', str(base / 'final_integration/heldout_demo_inputs'),
    '--out', 'outputs/runs/smoke_test',
    '--reference-code', str(code),
    '--dino-dir', '/content/models/dinov2-small',
    '--max-videos', '1',
])
```

Change `repo` only if you extracted the repository somewhere else. To test new videos, point `--video` to a permitted original delivery clip, not the already annotated demo.

If the original source cache is unavailable, use `python scripts/fetch_reference.py` after merging the artifact ZIP. The fetcher verifies every source file against the hash manifest. The detector and manifest/split hashes are also checked during export.

## Scene-only checkpoint export

Notebook [10_check_activity_variants](../notebooks/10_check_activity_variants.ipynb)
writes the verified alternative checkpoint and comparison to
`/content/drive/MyDrive/EdgeFleet-Cricket-Final/reference_baseline/submission_exports/scene_only_check/`.
Run its optional download cell to obtain `scene_only_check.zip`. In the repository root:

```bash
python scripts/import_scene_only.py ~/Downloads/scene_only_check.zip
python scripts/compare_variants.py
```

The importer checks the exported checkpoint SHA-256 against the verified summary and copies the exact comparison CSVs, confusion plot and summary to `outputs/metrics/activity/comparison/`. The patch archive contains notebook-display copies of the metrics; the Colab export supplies exact full-precision files. The original trained checkpoint remains unchanged.

For the Colab one-video test above, add these arguments to the inference command:

```python
'--activity', 'weights/activity_scene_only.pt',
```

Also use a new output directory such as `outputs/runs_scene/smoke_test`. Preserve the original detector, full feature configuration and reference code. Use a permitted original delivery, not an annotated demo. Inspect all five required output files and the failure CSV. This test is still pending for the alternative.

## Publish

Review reuse rights for the reference code and broadcast media. The upstream licence was not independently established. Exported data refers to the original source and interval; don't redistribute raw footage. Large weights/video files require Git LFS or a permitted release artifact.

```bash
git init
git lfs install
git lfs track "*.pt" "*.mp4"
git add .
git status
git commit -m "Cricket activity recognition"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```
