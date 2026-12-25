# Cricket activity recognition

Madhav Sukla Baidya · EdgeFleet.AI computer vision assessment

Player detection, tracking, contextual role assignment and delivery outcome classification for cricket broadcast clips. Given a single delivery, the pipeline produces an annotated video and structured frame/detection records.

| Player detector (mAP50) | Track continuity | Activity macro-F1 (development OOF) | Activity accuracy (held-out) |
| :---: | :---: | :---: | :---: |
| **97.97%** | **98.33%** | **0.8821** | **48.94%** |

The four figures come from different tasks and splits. Leg-bye is not supported by the current checkpoint; bowler is included under `other`.

## Demo

| Normal · 92.8% | Wide · 66.9% |
| :---: | :---: |
| [![Normal delivery](docs/assets/demo_normal.jpg)](outputs/demo/normal/annotated.mp4) | [![Wide delivery](docs/assets/demo_wide.jpg)](outputs/demo/wide/annotated.mp4) |
| **Four · 84.2%** | **Six · 53.2%** |
| [![Four](docs/assets/demo_four.jpg)](outputs/demo/four/annotated.mp4) | [![Six](docs/assets/demo_six.jpg)](outputs/demo/six/annotated.mp4) |

The previews show the first example of each class in the balanced evaluation. Confidence is the model's clip-level probability. These renders use cached activity features with fresh detection/tracking. See [demo files](outputs/demo/) for the full videos; matching CSV/JSON files are available through the [artifact export](docs/drive_export.md).

Role colours: yellow — striker; orange — non-striker; white — umpire; blue — wicketkeeper; grey — other.

## Run inference

Python 3.10+ with a CUDA-enabled PyTorch installation, FFmpeg on PATH, and the two trained checkpoints.

```bash
pip install -r requirements.txt
pip install -e .
python scripts/fetch_reference.py

python -m cricket_cv.pipeline.run \
    --video path/to/delivery.mp4 \
    --out outputs/runs/demo
```

`python inference.py --video ...` is an equivalent entry point. Pass a directory of clips for batch processing; `--max-videos 1` is useful for a smoke test.

Place the trained files in `weights/` and the exported feature/source configurations in `configs/`. See [Colab instructions and export paths](docs/drive_export.md). Inference retrieves DINOv2-small and the pose checkpoint on the first run. The source retrieval script restores the pinned upstream Python implementation rather than changing the classifier architecture.

Each video gets:

| Output | Contents |
| --- | --- |
| `annotated.mp4` | Bounding boxes, track IDs, contextual roles, delivery and confidence |
| `detections.csv` | One row per observed person per frame |
| `frames.csv` | Time, shot ID, detection count and outcome probabilities |
| `annotations.json` | Frame records with nested detection annotations |
| `summary.json` | Clip prediction, coverage and tracking diagnostics |

The pipeline expects one delivery per clip. It does not locate events within an entire innings or infer leg-bye from uncertain predictions.

To use the optional scene-only classifier, first import the checkpoint exported by notebook 10:

```bash
python scripts/import_scene_only.py ~/Downloads/scene_only_check.zip
python -m cricket_cv.pipeline.run \
    --video path/to/delivery.mp4 \
    --activity weights/activity_scene_only.pt \
    --out outputs/runs_scene
```

Both classifiers use the same exported feature configuration and full runtime featurizer. The scene-only head uses the first 768 scene features; the other dimensions are not passed to it. The default checkpoint remains `weights/activity_classifier.pt`.

## Method

![System architecture](docs/assets/architecture.svg)

- **Detection** — YOLO11m fine-tuned on 4,962 images from five Roboflow datasets.
- **Tracking and roles** — ByteTrack, camera-cut detection, class votes and shot-level role optimisation. Batter ends are determined using relative depth, the umpire and wicketkeeper.
- **Activity** — 24 sampled frames; DINOv2 scene and player-crop features, pose/signal features and a three-member gated temporal ensemble. Development-only strategy selection addresses source/group imbalance. The optional three-member scene-only head uses the 768-dimensional scene slice.
- **Integration** — Roles and delivery predictions are combined in per-frame annotations.

## Results

### Player detection — 424 test images

| Class | Precision | Recall | AP50–95 |
| --- | ---: | ---: | ---: |
| Batter | .947 | .938 | .847 |
| Wicketkeeper | .981 | .916 | .806 |
| Umpire | .987 | .975 | .876 |
| Other | .961 | .945 | .840 |
| **All** | **.969** | **.944** | **.842** |

![Detector precision-recall curve](docs/assets/detector_pr_curve.png)

### Role stability — 40 videos

| Diagnostic | Framewise | Shotwise |
| --- | ---: | ---: |
| All role flips | 38 | 0 |
| Striker/non-striker flips | 4 | 0 |
| Role-cap violation frames | 5 | 3 |

Track continuity: 98.33%; frame detection coverage: 95.54%. These are consistency diagnostics, not ground-truth role or identity accuracy.

### Activity classification

397 clips across normal, wide, four and six; 209 development and 188 held-out clips. Three leg-bye clips are kept separately.

| Model / protocol | Pooled CV accuracy | CV macro-F1 | Held-out accuracy |
| --- | ---: | ---: | ---: |
| Clip duration only | 44.33% | .2478 | 27.66% |
| Scene only | 69.02% | .7157 | 51.60% |
| Scene + pose | 71.28% | .7334 | 50.53% |
| Gated close-ups (Phase 4) | 70.53% | .7260 | 48.40% |

![Feature ablation](docs/assets/activity_ablation.png)

Selecting source/group weights on development folds alone improved the gated model's held-out macro-F1 from .4674 to .5117. The final ensemble obtained 48.94% exact accuracy and 60.01% macro precision on the full 188-clip test. Grouping four/six as boundary gives 53.72% accuracy and 74.62% macro precision. On a balanced 52-clip subset, exact accuracy was 55.77%. At a confidence threshold of .70, 25 of 29 accepted predictions were correct (86.21% selective accuracy, 55.77% coverage).

The full tables, protocol distinctions, source-specific failures and proposal are in [the report](REPORT.md) ([PDF version](Edgefleet_Report.pdf)). The original observed metrics are also in [machine-readable form](outputs/metrics/observed_metrics.json).

### Verified held-out variant comparison

The follow-up [checkpoint check](notebooks/10_check_activity_variants.ipynb) compared all four ensembles on identical clip IDs and labels. No training or feature re-extraction was performed.

| Model | Correct / 188 | Accuracy | Macro precision | Macro-F1 | Normal recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated (Phase 4B, default) | 92 | 48.94% | .6001 | .5117 | .2427 |
| Scene only | 97 | 51.60% | .5989 | .5397 | .3107 |
| Scene + pose | 95 | 50.53% | .5925 | .5320 | .2913 |
| Gated close-ups (Phase 4) | 91 | 48.40% | .5692 | .4674 | .2718 |

Scene-only had the highest observed test macro-F1 and accuracy. It corrected 12 gated mistakes and regressed on seven previously correct predictions (net +5). On the locked balanced subset it scored 32/52 (61.54%, macro-F1 .5947); on the forced external subset it scored 50/130 (38.46%, macro-F1 .3800). Macro precision on all 188 clips was marginally lower, and CricBench performance remained weak (26.61%). Both checkpoints reproduced all 188 cached predictions within tolerance.

![Paired test confusion matrices](outputs/metrics/activity/comparison/confusion_comparison.png)

The scene-only model is available as an alternative, not a post-hoc replacement of the development-selected gated baseline. This is a retrospective comparison on a test set that had already been inspected. The alternate CLI path still requires a fresh raw-video smoke test. See [comparison files](outputs/metrics/activity/comparison/) and [the report](REPORT.md).

### Limitations

- The test set contains substantial external footage; CricBench generalisation was poor.
- Group identifiers can be proxies rather than confirmed match IDs, and labels come from source metadata without a manual audit.
- A consistent track role can still be wrong. MOTA, IDF1 and role accuracy were not measured because there are no annotations.
- Only three leg-bye clips were collected, so they were excluded from training. The proposed signal-specific extension is not implemented.

## Reproduce

```bash
pip install -r requirements-train.txt
pip install -e .

# Detector (needs ROBOFLOW_API_KEY)
python scripts/download_detector_data.py
python scripts/merge_yolo_datasets.py
python scripts/train_detector.py

# Delivery clips (existing source labels; no independent human audit)
python scripts/collect_deliveries.py
python scripts/select_deliveries.py --trust-source-labels
python scripts/prepare_deliveries.py --csv data/collection/selected_clips.csv --out data/prepared

# Activity: use the completed detector and pinned source
python scripts/fetch_reference.py
python scripts/extract_activity_features.py --data data/prepared --crop-detector outputs/runs/detector/detector_round1.pt
python scripts/train_activity.py --data data/prepared
```

To recompute the four-model comparison from the original exported prediction tables, run `python scripts/compare_variants.py`.

All reported results come from the Colab notebooks in `notebooks/`, which are the reference for reproducing them. `scripts/` and `src/cricket_cv/` are a modular port of the same code, covered by the unit tests but not yet run end to end for GPU training. See [reproduction notes](docs/reproduce.md) for the run sequence. To reproduce inference, use the exported trained models instead of retraining.

Run the CPU-safe geometry, dataset and metric checks with:

~~~bash
python -m unittest discover -s tests -v
~~~

## Repository layout

```text
configs/                 detector sources, class mappings, tracker settings
data/                    interval metadata, manifests and splits
docs/                    diagrams, evaluation figures and reproduction notes
notebooks/               Colab experiments that produced the reported results
outputs/demo/            fixed rendered examples and annotations
outputs/metrics/         experiment metrics and tables
scripts/                 dataset preparation, training and evaluation commands
src/cricket_cv/
  detect/                tracking, camera cuts and role geometry
  activity/              features, gated/scene ensembles and training
  data/                  clip preparation and group splits
  pipeline/              video inference, overlays and exports
  evaluation/            outcome and tracking diagnostics
tests/                   synthetic and data-contract checks
weights/                 detector and classifier checkpoints
```

## Data and acknowledgement

This implementation adapts the publicly documented methodology and pinned feature/model code of [Shivam Patel's cricket-activity repository](https://github.com/shivam-git-acc/cricket-activity) (revision `dd447f70ba68f49b2247576ea266b0a8116a7acb`). The activity dataset and measured results here are independent of its reported scores. See the [dataset sources](docs/dataset_documentation.md) and [report](REPORT.md) for credits.

Check upstream code, data and broadcast media permissions before public redistribution; omit the demo videos and preview images if reuse is not permitted. Raw source data and upstream code are not included.
