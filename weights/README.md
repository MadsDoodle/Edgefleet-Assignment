# Model weights

Collect using the completed-run artifact export.

| File | Model |
| --- | --- |
| `detector_round1.pt` | Four-class YOLO11m, used for boxes and activity crops |
| `activity_classifier.pt` | Phase 4B gated ensemble, 24 frames, 2316-dimensional input |
| `activity_baseline_phase4.pt` | Optional earlier gated ensemble for comparisons |
| `activity_scene_only.pt` | Optional Phase 4C scene-only `concat` ensemble, 24 frames, 768-dimensional input |

The feature configuration verifies the detector SHA-256. The actual models are not included in the source archive because the trained files are on Drive. To install the verified scene-only export, run `python scripts/import_scene_only.py ~/Downloads/scene_only_check.zip` from the repository root. The original gated model remains the default; the new checkpoint contains its own verified feature slice. No retraining is needed.
