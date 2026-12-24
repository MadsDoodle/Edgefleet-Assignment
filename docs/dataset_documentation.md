# Dataset documentation

## Player roles (Phase 1)

Five Roboflow Universe YOLOv8 exports, versions pinned by source_versions.json:

| Source | Version | Images |
|---|---:|---:|
| [Cricket](https://universe.roboflow.com/cricket-jjknd/cricket-oftm6) | 3 | 2297 |
| [Player detection](https://universe.roboflow.com/adrian-charan/cricket-player-detection-vpvg4) | 5 | 947 |
| [Bowling speed](https://universe.roboflow.com/university-vzscu/bowling-speed-r3pce) | 2 | 574 |
| [Player detection](https://universe.roboflow.com/richa/cricket_player_detection-uvr6z) | 1 | 667 |
| [Players detection](https://universe.roboflow.com/admin-xy1st/cricket_players_detection) | 1 | 477 |

Use the Phase 1 notebook with the Colab secret ROBOFLOW_API_KEY, or scripts/download_detector_data.py with the same key in the environment. The notebook caches original ZIPs under phase1/dataset_cache, remaps class names, converts polygons to boxes, and rebuilds a local YOLO dataset. Source splits are preserved; the four detector classes are batter, wicketkeeper, umpire and other. See outputs/metrics/detector/class_mapping.csv for exact mappings and merged_counts.csv for counts. Cross-source duplicate leakage was not conclusively excluded.

## Video activity (Phase 3)

- [Kaggle cricket videos](https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls), version 3: legal→normal, wide→wide; exclude LBW and no-ball.
- [CricBench](https://huggingface.co/datasets/cricverse/CricBench), revision 5495843ece90a5ddac42b6f4462a84c07e8cc78b.
- [Cricket Delivery Videos](https://huggingface.co/datasets/taha1418/Cricket_Delivery_Videos), revision 08bf48089f8a7fe10e697269a341249f5dc0c5d5.

The supplied metadata determines candidate outcomes. The final run trusted supplied labels; they were not manually verified. Candidate counts: normal 274, wide 43, four 140, six 66, legbye 3. 400 prepared, 1 duplicate removed in the screening, 0 cuts failed, 28,727 extracted JPEGs. Source video intervals and outcome/provenance are in data/provenance.csv; manifest paths are relative to the Phase 3 data directory.

| Class | Train | Val | Test |
|---|---:|---:|---:|
| normal | 45 | 10 | 103 |
| wide | 29 | 1 | 13 |
| four | 59 | 26 | 45 |
| six | 28 | 11 | 27 |
| reserved legbye | 0 | 0 | 3 |

Canonical manifest/splits exclude reserved leg-byes: 397 four-class instances. Preview manifests describe the original 400. Group IDs are disjoint across splits but may be proxies; 130 clips are forced external. The balanced 52 subset belongs to the same 188 test clips, not a new test. Source/class confounding and label noise are limitations.

## Licensing and privacy

Check each dataset card and original footage terms. Public access does not imply permission to redistribute. Retain source URLs, timestamps, manifests and citations when permitted; do not publish raw dataset archives, API keys or private Drive source cache. Publish processed examples only where permitted. The proposed umpire gesture datasets and Cricsheet were researched but not used to train this baseline.
