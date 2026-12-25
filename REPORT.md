# Cricket broadcast activity recognition and contextual player identification
**EdgeFleet.AI Computer Vision Assessment | Technical report**  
Madhav Sukla Baidya | 24 December 2026; checkpoint follow-up 25 December 2026

## Executive summary
This project combines a fine-tuned cricket-specific player detector, identity tracking, contextual role assignment and a temporal activity classifier. A single-delivery video is processed into an annotated MP4 and frame-level CSV and JSON files. The development process reproduced an existing public cricket-activity methodology, adapted it to independently assembled public datasets, and measured multiple generalisation and ablation experiments.

The four-class YOLO11m detector obtained 97.97% mAP@50 and 84.25% mAP@50–95 on 424 source test images. The contextual role assignment supports striker, non-striker, umpire, wicketkeeper and other person. In a 40-video diagnostic, shot-level optimisation eliminated four observed striker/non-striker flips, with 98.33% track continuity. These are consistency diagnostics rather than ground-truth role classification or identity accuracy.

The final activity ensemble obtained 48.94% accuracy and 0.5117 macro-F1 on a 188-clip previously held-out benchmark. On a balanced 52-clip subset, its accuracy was 55.77%. A development-selected confidence threshold yielded 86.21% accuracy on 29 accepted predictions, at 55.77% coverage. All 52 videos rendered successfully. The baseline is incomplete for the full assessment because leg-bye was not trained or evaluated as an outcome. A proposed explicit gesture stream and delivery-window refinement are discussed separately; they were not implemented.

A follow-up paired ablation recovered the existing scene-only checkpoint, obtaining 51.60% test accuracy and .5397 macro-F1 on the same previously inspected holdout (97/188). Its predictions were reproduced from cached features. The default gated model and its original results are unchanged; the alternative has not yet completed a fresh live inference test.

## 1. Problem and scope
The assessment requires delivery-level outcomes (wide, leg-bye and boundary), five contextual player roles, stable tracking identities where possible, video overlays, confidence scores and structured frame annotations. The implemented outcome vocabulary is normal, wide, four, six. There is no separate bowler class because the brief includes fielding players under other person. Boundary is also evaluated as the sum of four and six probabilities. Inputs must be individual delivery clips; automatic full-match segmentation and exact event localisation are not implemented. The renderer repeats the clip-level activity prediction on every frame.

| Requirement | Implementation and status |
|---|---|
| Wide and boundary | Implemented and evaluated; generalisation limited |
| Leg-bye | Missing: three clips reserved, not a learned outcome |
| Five player roles | Implemented through four-class detection plus contextual batter assignment |
| Tracking IDs | ByteTrack, reset on detected cuts; no cross-shot identity guarantee |
| Bounding boxes, role and outcome confidence | Implemented in processed videos and annotations |
| CSV, JSON, MP4 | Implemented; 52 cached-feature integrated renders and 4 initial live demos |
| Public repository, trained weights, demonstration | Code and export procedure supplied; publish only permitted material |
| Reproducibility | Notebook lineage, pinned source revision and checkpoints; Drive export required |

## 2. Implemented system architecture
The system has two parallel paths. A detection and tracking branch processes every decoded frame. An activity branch samples 24 frames and aggregates appearance and pose evidence. The two branches converge in the renderer. The clip outcome is not a frame-localised label. The confidence threshold is an evaluation diagnostic only; the renderer still displays the top prediction.

[Mermaid source: architecture.mmd](docs/architecture.mmd)

~~~mermaid
flowchart TD
    V[Single delivery clip] --> D[YOLO11m role detector]
    D --> T[ByteTrack and shot reset]
    T --> R[Shot-level role optimisation]
    V --> S[24 sampled frames]
    S --> F[DINOv2 scene and crops plus pose signals]
    F --> G[Three gated classifiers]
    G --> O[Mean class probabilities]
    R --> X[Overlay and exporters]
    O --> X
    O --> C[Selective confidence diagnostics]
    X --> Y[MP4 and per-frame CSV / JSON]
~~~

## 3. Player detection dataset and preparation
Five public Roboflow Universe exports were downloaded using pinned dataset versions. Source splits were preserved rather than randomly re-splitting pooled images. Source-prefixed filenames avoided collisions. Original labels were mapped into batter, wicketkeeper, umpire and other; ball, bat, wicket and invalid labels were dropped. Bowlers and fielders map to other; both batting ends map to batter. Where annotation rows used polygon coordinates, the enclosing axis-aligned bounding box was calculated. Empty annotations were retained as background samples. Images and corresponding labels were checked for matching stems, valid class IDs and normalised coordinates. No guarantee of match-disjoint or near-duplicate-free detector test images is made.

| Roboflow workspace/project | Version | Train | Val | Test |
|---|---:|---:|---:|---:|
| cricket-jjknd/cricket-oftm6 | 3 | 1847 | 225 | 225 |
| adrian-charan/cricket-player-detection-vpvg4 | 5 | 663 | 190 | 94 |
| university-vzscu/bowling-speed-r3pce | 2 | 401 | 116 | 57 |
| richa/cricket_player_detection-uvr6z | 1 | 583 | 56 | 28 |
| admin-xy1st/cricket_players_detection | 1 | 417 | 40 | 20 |
| **Total** | | **3911** | **627** | **424** |

| Split | Images | Batter boxes | Keeper boxes | Umpire boxes | Other boxes | Empty labels |
|---|---:|---:|---:|---:|---:|---:|
| Train | 3911 | 5326 | 1937 | 2119 | 3814 | 209 |
| Validation | 627 | 991 | 346 | 344 | 826 | 23 |
| Test | 424 | 642 | 226 | 235 | 499 | 31 |

The dataset contains 4,962 images and 17,305 mapped boxes (13,196 train, 2,507 validation, 1,602 test). Training annotations are imbalanced, with batter most common. All test images were evaluated, including 31 backgrounds. Source versions and actual class mapping are preserved in the exported files.

## 4. Detector training and evaluation
The detector was initialised from COCO-pretrained YOLO11m and fine-tuned for 60 epochs, input size 960, A100 batch size 32, patience 15, seed 0, HSV hue 0.01, horizontal flip 0.5, mosaic 1.0, and mosaic off for the last 10 epochs. The selected best checkpoint was exported. Optimiser and other run parameters are available in the original args.yaml. Training finished in 0.644 hours (38.64 minutes) on an A100-SXM4-40GB. The fused checkpoint contains 20,033,116 parameters (67.8 GFLOPs); file size logged as 40.6 MB.

| Split/metric | Value |
|---|---:|
| Validation precision / recall | 95.4% / 95.3% |
| Validation mAP@50 / mAP@50–95 | 97.6% / 83.4% |
| Test precision | 96.90% |
| Test recall | 94.35% |
| Test mAP@50 | 97.97% |
| Test mAP@50–95 | 84.25% |
| Test preprocess / inference / postprocess | 1.1 / 4.8 / 0.5 ms per image |

| Test class | Instances | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|---:|
| Batter | 642 | .947 | .938 | .977 | .8470 |
| Wicketkeeper | 226 | .981 | .916 | .975 | .8061 |
| Umpire | 235 | .987 | .975 | .989 | .8764 |
| Other | 499 | .961 | .945 | .978 | .8404 |

The detector score describes the four base classes on the source test split, not five-role end-to-end accuracy or a new broadcast-domain benchmark. No separate Round 2 bowler model was used.

## 5. Tracking and contextual roles
ByteTrack associates detections across nearby frames using motion and bounding-box matching, including lower-confidence candidates. Detection confidence is 0.25 at inference; tracking thresholds are high 0.4, low 0.1, new track 0.5, match 0.8, buffer 60 frames. HSV histogram and pixel differences detect hard cuts; the tracker resets at a cut to limit false identity propagation. IDs are offset across shots rather than pretending identity is maintained across cuts.

The provisional online role assignment uses exponentially decayed class votes and relative actor locations. In the offline shot solver, observations are partitioned when IoU jumps, adjacent short or consistent parts are merged, and a confidence-weighted objective with soft role caps is optimised. There may be up to two batters, one keeper and two umpires. Batter end assignment uses bounding-box foot points, depth/order, the umpire's location as camera-direction evidence and keeper proximity. Early overlapping frames have one-second half-life weights; the solver chooses consistent labels across the shot. The original synthetic normal and reverse camera tests check geometry and a hard cut, not real-data accuracy.

| Phase 2 diagnostic, 40 videos | Value |
|---|---:|
| Videos completed / failed | 40 / 0 |
| Frames / tracked detections | 2,803 / 11,273 |
| Unique shot track groups / camera cuts | 275 / 3 |
| Frame detection coverage | 95.54% |
| Mean detection confidence / mean role confidence | 86.68% / 84.95% |
| Mean observed track duration | 1.11 s |
| Track continuity (observed frames / inclusive span) | 98.33% |
| All role flips, framewise → shotwise | 38 → 0 |
| Striker/non-striker flips | 4 → 0 |
| Frames violating soft role caps | 5 → 3 (40% reduction) |

A frame counts as covered if at least one track is detected. A role flip is a label change between consecutive observations of the same shot track. Missing detections are not counted as identification failures by these diagnostics. No human-labeled identity/role review was completed, so accuracy, MOTA, IDF1 and HOTA are not reported. Zero flips may also occur for consistently incorrect labels.

![Role stability diagnostic from the executed Phase 2 notebook.](docs/assets/role_stability.png)

## 6. Delivery dataset, annotations and splits
Videos were independently collected from three public data sources: the Kaggle cricket legal/wide/LBW/no-ball collection (version 3), Hugging Face cricverse/CricBench (revision 5495843ece90a5ddac42b6f4462a84c07e8cc78b) and taha1418/Cricket_Delivery_Videos (revision 08bf48089f8a7fe10e697269a341249f5dc0c5d5). Source metadata and annotation fields were used to map outcomes. Kaggle legal deliveries map to normal and wide deliveries to wide; LBW and no-ball are excluded. CricBench uses annotated legality, extras and boundary outcomes; delivery-videos uses its supplied outcome field. Source annotations were ultimately trusted without individual human review, after relaxing strict pitch-window rejection. This may retain irrelevant frames and noisy temporal boundaries.

Candidate clips were screened for exact file/window hash duplicates and sampled-frame perceptual similarity, including mirrored footage. One duplicate was removed in the final screening; this is a heuristic, not proof of absence of all overlap. Selection used class targets and source round-robin, filling remaining quotas to 400. FFmpeg produced resized H.264 clips at 25 FPS with width at most 1280; JPEG frames were sampled at 5 FPS. The preparation log reports 400 successfully prepared clips, 0 failures and 28,727 extracted frames.

| Class | Candidate count | Target | Prepared | Train | Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 274 | 110 | 158 | 45 | 10 | 103 |
| Wide | 43 | 90 | 43 | 29 | 1 | 13 |
| Four | 140 | 85 | 130 | 59 | 26 | 45 |
| Six | 66 | 65 | 66 | 28 | 11 | 27 |
| Leg-bye | 3 | 50 | 3 | 0 | 0 | 3 |
| Total | 526 | 400 | 400 | 161 | 48 | 191 |

Three leg-bye clips were reserved and excluded from the classifier. The canonical four-class manifest contains 397 clips: 161 train, 48 val and 188 test. Train plus validation (209 clips) is development. 130 test clips were explicitly forced external. 98 group IDs were reported for the original 400-clip corpus and the four-class verification. Groups are disjoint across assigned splits, but some are proxy IDs rather than confirmed real matches; the result is not necessarily match-independent. There was only one wide validation clip. All 52 balanced demo labels and all 209 development labels in Phase 4B were unreviewed. Raw footage and extracted frames should not be redistributed unless permitted.

![Dataset coverage and split distributions before reserving leg-bye.](docs/assets/delivery_dataset_distribution.png)

## 7. Activity model and training
The reference feature extraction combines frozen DINOv2 appearance embeddings for the scene, umpire crop and striker crop (768 dimensions each), two crop-presence indicators and ten pose/signal features, for 2,316 dimensions per frame. A YOLO11s-pose model is used by the reused feature extractor. Crop selection uses the Phase 1 detector. For each clip a uniform 24-frame view and five jittered views are cached; clips longer than five seconds have two additional short views during training. The feature arrays are saved as float16 and converted to float32 before classifier inference.

The gated temporal model uses crop evidence in addition to scene/pose and learns a temporal attention representation. Three seeded models (0, 100, 200 for the final ensemble) are averaged in probability space. Training used AdamW, 60 epochs, batch 16, max LR 0.001, weight decay 0.01, OneCycleLR, label smoothing 0.1, nonzero-feature Gaussian noise std 0.02 and gradient clipping 1. The reference class-weight strategy computes inverse class frequency. Phase 4B compares this with square-root tempering and source/group weighting; the latter reduces dominance of frequent source/group combinations. Development-only out-of-fold macro-F1 selected source_group.

### Phase 4 baseline evaluation
The five-fold pooled OOF protocol contains fold 0 (the 188 held-out clips) and development folds 1–4. Forced external rows were excluded from training in all folds. Other non-forced test rows can enter training for development-fold predictions in this earlier CV experiment; hence this older pooled CV is a separate exploratory protocol, not an uncontaminated development-only result. The separate final holdout model trained only on 209 development clips.

| Fold | Train | Evaluated | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| 0 | 209 | 188 | .4947 | .5074 |
| 1 | 219 | 48 | .8333 | .7969 |
| 2 | 217 | 50 | .9400 | .8703 |
| 3 | 212 | 55 | .8909 | .8708 |
| 4 | 211 | 56 | .9107 | .9015 |
| Pooled OOF | — | 397 | .7053 | .7260 |

The pooled OOF macro precision was .750 and macro recall .760. Separate model fit on all development yielded test accuracy .4840 and macro-F1 .4674 (macro precision .569, recall .558). External subset accuracy .3308 and macro-F1 .3077.

### Phase 4B generalisation and training-weight ablation
| Strategy (209 development OOF rows) | Accuracy | Macro-F1 |
|---|---:|---:|
| Reference weights | .8660 | .8701 |
| Tempered class weights | .8612 | .8598 |
| Source/group weights (selected) | .8756 | .8821 |

| Held-out subset | N | Phase 4 accuracy / F1 | Phase 4B accuracy / F1 |
|---|---:|---:|---:|
| All test | 188 | .4840 / .4674 | .4894 / .5117 |
| Forced external | 130 | .3308 / .3077 | .3308 / .3474 |
| Non-forced | 58 | .8276 / .4267 | .8448 / .4378 |

There were six newly correct and five newly wrong predictions: a net gain of one clip. Macro-F1 improved more than accuracy. The reused benchmark was previously inspected; it is not a new untouched test. The improvement is not evidence of a broad external-domain breakthrough.

| Class (support) | Phase 4 P / R / F1 | Phase 4B P / R / F1 |
|---|---:|---:|
| Normal (103) | .933 / .272 / .421 | .833 / .243 / .376 |
| Wide (13) | .571 / .308 / .400 | .750 / .462 / .571 |
| Four (45) | .424 / .800 / .554 | .402 / .867 / .549 |
| Six (27) | .348 / .852 / .495 | .415 / .815 / .550 |

| Source | N | Phase 4 accuracy / present-class F1 | Phase 4B accuracy / present-class F1 |
|---|---:|---:|---:|
| CricBench | 109 | .2202 / .1665 | .2018 / .1581 |
| Cricket Delivery Videos | 58 | .8276 / .5689 | .8448 / .5838 |
| Kaggle | 21 | .9048 / .9000 | 1.0000 / 1.0000 |

The Kaggle score is on a small two-class subset, not comparable to full multi-class accuracy. CricBench contributes most of the test clips and much of the domain-shift failure. Source-by-class confounding, varying camera views and durations, annotation noise and incomplete event windows are plausible causes, not proven causal findings.

![Phase 4 versus Phase 4B test confusion matrices.](docs/assets/weighting_test_confusion.png)

### Phase 4C feature ablation
| Variant | Pooled CV accuracy | CV macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Clip length only | 44.33% | .2478 | 27.66% |
| Scene only | 69.02% | .7157 | 51.60% |
| Scene + pose | 71.28% | .7334 | 50.53% |
| Scene + pose + gated close-ups | 70.53% | .7260 | 48.40% |

Scene only uses 768 dimensions (897,029 trainable parameters); scene plus pose uses 778 (899,609 parameters). The original gated model is reused. Pose improved pooled CV versus scene only but did not improve the final held-out accuracy. The simpler scene-only classifier was strongest on this observed test; it was not substituted post hoc for the Phase 4B deployed baseline. The variants also differ architecturally, so the experiment is not an isolated causal crop ablation. Leg-bye recall is unavailable for all variants.

![Measured feature ablation from Phase 4C.](docs/assets/activity_ablation.png)

### Follow-up checkpoint comparison (25 December 2026)

The four cached prediction tables were aligned by the exact 188 held-out clip IDs and their outcome labels, using the unchanged original manifest and splits. The Phase 4C scene-only `concat` head was exported with explicit feature-slice metadata, without changing trained tensors. All three original seed states (0, 100, 200) were verified. A cached-feature replay reproduced 188/188 predicted classes for each of the scene-only and Phase 4B gated ensembles; maximum absolute probability differences were approximately 0.000007 and 0.000005, respectively.

| Variant | Correct | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Phase 4B gated | 92/188 | .4894 | .6001 | .5964 | .5117 |
| Scene only | 97/188 | .5160 | .5989 | .6123 | .5397 |
| Scene + pose | 95/188 | .5053 | .5925 | .6148 | .5320 |
| Gated close-ups (Phase 4) | 91/188 | .4840 | .5692 | .5578 | .4674 |

| Test subset | N | Phase 4B accuracy / F1 | Scene-only accuracy / F1 |
|---|---:|---:|---:|
| Forced external | 130 | .3308 / .3474 | .3846 / .3800 |
| Non-forced | 58 | .8448 / .4378 | .8103 / .4186 |
| Locked balanced | 52 | .5577 / .5281 | .6154 / .5947 |

| Class | Gated recall | Scene-only recall |
|---|---:|---:|
| Normal | .2427 | .3107 |
| Wide | .4615 | .5385 |
| Four | .8667 | .8222 |
| Six | .8148 | .7778 |

Scene-only corrected 12 gated mistakes and made seven new errors, for a net gain of five clips (+2.66 percentage points accuracy, +.0280 macro-F1). CricBench accuracy increased from .2018 to .2661 (109 clips); Cricket Delivery Videos declined from .8448 to .8103 (58 clips); the small Kaggle subset remained at 1.0000 (21 clips). The additional streams may be noisy under broadcast shift, but architecture differences, source/class confounding and label quality also limit causal interpretation. The increase is modest, macro precision did not improve, and the external holdout remains challenging.

The gated ensemble remains the default because it was selected through development-only strategy evaluation. Scene-only is an optional checkpoint, not a newly selected model with an independent test score. The full runtime extraction remains 2,316 dimensions; only the classifier input is sliced, so no inference-speed improvement is established. A live raw-video test of the alternative is still pending. Leg-bye remains unsupported.

![Verified paired confusion matrices.](outputs/metrics/activity/comparison/confusion_comparison.png)

The [executed notebook](notebooks/10_check_activity_variants.ipynb), [comparison tables](outputs/metrics/activity/comparison/) and `scripts/compare_variants.py` provide the evidence. The original PDF is the 24 December baseline snapshot; this Markdown report includes the follow-up.

## 8. Integration and extended evaluation
Phase 6 ran a raw-video activity extraction and fresh detection/tracking pipeline on four fixed held-out example clips on an L4. Normal, four and six were predicted correctly; a wide was mistaken for four (confidence .474). Three of four is a smoke-test result, not overall accuracy. Output samples contained actual tracks, labels, confidence and annotations.

| Live Phase 6 demo class | Predicted | Confidence | Frames | Coverage | Time (s) |
|---|---|---:|---:|---:|---:|
| Wide | Four | .4736 | 784 | .3074 | 21.93 |
| Six | Six | .7311 | 1918 | .3775 | 46.79 |
| Four | Four | .8467 | 111 | .6757 | 6.03 |
| Normal | Normal | .9328 | 68 | .9853 | 3.35 |

Live smoke test: 2,881 frames, 3,004 detections, zero striker/non-striker flips, approximately 78.10 seconds recorded per-clip processing.

Phase 6B evaluated temporal view count using the existing Phase 4B development fold checkpoints and cached features, excluding their own fold from each model's training. One view was selected on macro-F1. A threshold of 0.70 was determined on development predictions with a minimum development coverage constraint. The balanced subset was randomly fixed with seed 42 and 13 clips per class before predictions, using all 13 available wide test clips.

| Development OOF views | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 1 | .8756 | .8968 | .8707 | .8968 | .8821 |
| 3 | .8612 | .8829 | .8544 | .8829 | .8667 |
| 6 | .8660 | .8893 | .8617 | .8893 | .8736 |

| Cached-feature benchmark | N | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Full four-class | 188 | .4894 | .5964 | .6001 | .5964 | .5117 |
| Full three-class (boundary grouped) | 188 | .5372 | .5616 | .7462 | .5616 | .5303 |
| Balanced four-class | 52 | .5577 | .5577 | .5620 | .5577 | .5281 |
| Balanced three-class | 52 | .6538 | .5385 | .6638 | .5385 | .5371 |

The three-class evaluation is normal, wide, boundary; it does not measure all mandatory assessment events. Boundary is evaluated using p(four)+p(six), not by retrospectively relabelling only correct predictions. Four-class results correspond to 92/188 and 29/52 correct. With confidence threshold 0.70, 29/52 predictions were accepted and 25/29 correct (86.21% selective accuracy, 55.77% coverage). The remaining 23 are abstentions for evaluation, not correct predictions. This conditional metric is useful for uncertain cases but cannot replace unconditional accuracy.

### Extended rendering diagnostics
| Metric | Value |
|---|---:|
| Videos completed / failed | 52 / 0 |
| Frames / detections | 24,270 / 24,288 |
| Frame-weighted detection coverage | 35.57% |
| Striker/non-striker flips | 0 |
| Recorded per-clip time | 631.43 s (10.52 min) |
| Throughput (frames / recorded time) | 38.44 FPS |

The extended run used an A100-SXM4-80GB, cached activity features and fresh detection/tracking/rendering. Timing excludes original feature extraction, initial model loading and cache preparation; it is not live inference throughput. The lower coverage relative to Phase 2 reflects a different, more heterogeneous set with long clips and possibly non-pitch views. It warrants annotation-based review; no direct recall comparison is made.

![Balanced 52-clip confusion matrices, four-class and boundary-aggregated.](docs/assets/balanced_confusions.png)

## 9. Output contract and reproducibility
The CLI accepts one file or a folder of delivery clips, validates checkpoint/config compatibility, samples uniform frames and computes full activity features on a GPU. It exports annotated.mp4, detections.csv (one row per tracked person), frames.csv (one row even where no person is detected), annotations.json (frame list with bounding boxes, confidence, IDs and outcome), summary.json and completion markers. The CLI checks source hashes and uses video and checkpoint fingerprints to reuse completed outputs. The separate notebook preserves the experimentation lineage. Runtime requires CUDA, FFmpeg, the two trained checkpoints, the original feature configuration and pinned upstream activity Python source. The supplied source downloader verifies every Git blob against the original manifest; if upstream is unavailable, use the existing private Drive reference cache. The packaged CLI and reusable training scripts are refactors for delivery and have not been rerun on GPU; the original executed Phase 6 notebook is the empirical integration evidence.

## 10. Failure analysis and proposal (not implemented)
The domain gap is substantial: Phase 4B OOF macro-F1 is .8821 but the inspected test macro-F1 is .5117. The source comparison shows especially poor CricBench performance. There are only three leg-bye clips, all reserved, so claiming leg-bye accuracy or assigning all ambiguous clips to leg-bye would be misleading. Long clips may dilute the relevant event sequence in uniform sampling; the 31- and 77-second smoke-test examples illustrate the issue. Fine-tuning a separate bowler detector is not required by the brief and was deferred. A strong detector is not sufficient to solve activity classification.

Further review of an independent cricket CV report [R2] identified practical improvements: camera-aware delivery windows, explicit umpire pose classification and calibrated fusion. We propose the following extension, not yet implemented or validated.

~~~mermaid
flowchart TD
    V[Match footage] --> W[Proposed: delivery-window refinement]
    W --> A[Existing temporal appearance classifier]
    W --> U[Proposed: umpire crops and pose keypoints]
    U --> G[Proposed: gesture classifier and smoothing]
    A --> F[Proposed: calibrated late fusion]
    G --> F
    F --> L[Proposed: second look for leg-bye]
    L --> O[Five outcome classes and uncertainty]
~~~

1. **Delivery windows:** identify bowler-end pitch views and subsequent follow-up shots; examine fixed maximum window lengths on development data only. Preserve the key event and signal.
2. **Gesture recognition:** use the detected umpire crop, torso-normalised keypoints, relative wrist height, arm extension, knee/wrist proximity and temporal persistence. Distinguish wide, four, six, leg-bye, no signal, and other signals. No visible signal is not evidence of normal delivery.
3. **Data:** Roboflow projects sowmiya-chlws/cricket-umpire-togby, project3020/cricket-umpire and umpire/umpire_gestures-zgrrr include leg-bye gesture labels [R3–R5]. Check licenses, class counts and overlap (the two larger exports may duplicate each other). Image-level gesture recognition is not video outcome accuracy. Cricsheet ball-by-ball extras annotations [R6] can assist matching leg-bye labels to permitted full-match footage; timestamps must be aligned, verified by a reviewer and grouped by real match.
4. **Fusion:** keep the existing activity model as primary evidence and weight independent gesture probabilities only when the umpire is visible and reliable. Tune thresholds on development matches, evaluate on a genuinely new match-disjoint test. A separate targeted leg-bye benchmark must include verified positives and hard negative singles, and report precision, recall, F1 and coverage. Do not assume gains.
5. **Tracking verification:** label real test frames and identities; evaluate IDF1, MOTA and five-role accuracy with human ground truth. Improve cross-camera association only if validated.
6. **Deployment:** benchmark fresh feature extraction and rendering end to end, profile and optimise where needed; assess generalisation to new tournaments and venues.

Implementation and validation were deferred due to the assessment timeline. The baseline is a functioning partial solution, not a complete implementation of all requested events.

## 11. Sources and acknowledgements
- R1. Shivam, cricket-activity, https://github.com/shivam-git-acc/cricket-activity — pinned revision dd447f70ba68f49b2247576ea266b0a8116a7acb. Detection-data remapping, contextual role solver and activity architecture/feature extraction are based on this reference. Our independently assembled activity dataset, source/group-weight experiment, extended evaluation and integration are adaptations. Upstream license not checked; source is retrieved as a dependency, not bundled for redistribution. Verify permission before public distribution of derivatives and weights.
- R2. GojoSaturo0409, technical report, https://github.com/GojoSaturo0409/edgefleet-cricket-cv/blob/main/docs/technical_report.md — inspiration for the proposed delivery-window and gesture-fusion work, not a source of our scores or training clips.
- R3. https://universe.roboflow.com/sowmiya-chlws/cricket-umpire-togby
- R4. https://universe.roboflow.com/project3020/cricket-umpire
- R5. https://universe.roboflow.com/umpire/umpire_gestures-zgrrr
- R6. https://cricsheet.org/downloads/ — proposed only.
- Data: https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls ; https://huggingface.co/datasets/cricverse/CricBench ; https://huggingface.co/datasets/taha1418/Cricket_Delivery_Videos ; five Roboflow Universe projects listed in Section 3. Check each source's license and footage rights before distributing raw data or processed videos.
- Models: https://docs.ultralytics.com/ (YOLO11 detection, YOLO11 pose and ByteTrack integration); https://github.com/facebookresearch/dinov2 ; https://huggingface.co/facebook/dinov2-small ; https://github.com/ifzhang/ByteTrack .
- Experiment evidence: supplied Phase 1, 2, 3, 4/4B/4C, 6 and 6B notebooks, plus the Drive JSON/CSV exports. Tables in this report transcribe recorded outputs or derive simple rates from reported counts. No numerical results are borrowed from another repository.
