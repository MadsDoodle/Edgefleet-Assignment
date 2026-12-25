# Reproducing the experiments

The notebooks are the Colab runs behind the reported results. They use the original Drive paths, and their outputs were cleared because plots and videos are saved separately.

| Notebook | Original experiment |
| --- | --- |
| [01_train_detector](../notebooks/01_train_detector.ipynb) | Phase 1, 60-epoch YOLO11m training and test |
| [02_track_players](../notebooks/02_track_players.ipynb) | Phase 2, 40-video tracking/stability |
| [03_prepare_deliveries](../notebooks/03_prepare_deliveries.ipynb) | Phase 3, independent dataset and four-class manifest |
| [04_train_activity](../notebooks/04_train_activity.ipynb) | Phase 4, original gated classifier and pooled CV |
| [05_generalize_activity](../notebooks/05_generalize_activity.ipynb) | Phase 4B, development-only weight selection |
| [06_ablate_activity](../notebooks/06_ablate_activity.ipynb) | Phase 4C, duration/scene/pose/gated ablation |
| [07_run_inference](../notebooks/07_run_inference.ipynb) | Phase 6, original live integration |
| [08_evaluate](../notebooks/08_evaluate.ipynb) | Phase 6B, fixed 188/52-clip evaluation |
| [09_export_artifacts](../notebooks/09_export_artifacts.ipynb) | No-training collection of completed artifacts |
| [10_check_activity_variants](../notebooks/10_check_activity_variants.ipynb) | Four-variant comparison and cached checkpoint replay |

## Exact checkpoint inference

Use the [artifact export guide](drive_export.md). Do not change the detector, feature configuration, class order or model architecture. The Round 1 detector is used for both tracking and activity crops. The default classifier is the Phase 4B gated ensemble. The separately exported scene-only alternative uses a verified feature slice. See the [follow-up export instructions](drive_export.md#scene-only-checkpoint-export). Run from the repository root.

## Rebuilding models

The standalone scripts use the original detector-label conversion, clip encoding, grouped fold rule, feature sampling and Phase 4B training hyperparameters. They write new outputs rather than replacing published results. The collection and selection scripts use the three pinned dataset versions and the original source-specific label mapping, pitch-window heuristic, duplicate screening and source round-robin. The Colab notebook also includes contact sheets, optional extra/manual footage collection and review controls. The completed run explicitly trusted source labels, so the example command uses --trust-source-labels; without it, mandatory-review rows remain pending.

The exported `data/selected_clips.csv` contains paths to the original permitted videos. For a new environment, obtain those sources independently and update the paths (keep labels and intervals unchanged). Recutting may change hashes and feature cache identity, and not reproduce the saved binary checkpoints.

The standalone activity trainer uses the original unreviewed development labels, as in the completed run, selects among the three weighting methods using folds 1–4, and trains three final seeds on development. For the review workflow or older CV protocols, use the original notebooks. A newly extracted cache has its own `feature_config.json` in `features_crops/`; use this config for the new weights. For existing Phase 4 feature arrays, pass the original exported config with `--feature-config configs/feature_config.json`.

```bash
python scripts/evaluate_activity.py \
    --predictions outputs/runs/activity/metrics/test_predictions.csv \
    --out outputs/runs/activity/metrics/recomputed.json
```

This calculates the four-class, boundary-grouped and selective metrics on the supplied predictions. For the original balanced and multi-view protocol, use notebook 08.

## Hardware

The detector was trained on an A100 with batch 32 and 960px images. The notebooks record runtime versions. The modular pipeline needs CUDA and FFmpeg. The reported results come from the notebooks; the CLI and training scripts have not yet been run end to end on a GPU.
