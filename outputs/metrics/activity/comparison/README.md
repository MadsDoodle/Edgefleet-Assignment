# Activity variant comparison

Four existing ensembles, one locked 188-clip holdout. The 52 balanced clips are a subset, not an independent test.

These CSVs and the confusion plot were recovered from the executed notebook 10. Values use the displayed precision (four decimal places for comparison tables, six for replay). Per-class supports and correct counts are uniquely recoverable from the recorded split counts and recalls. `observed_notebook.json` records the visible verification result; it does not invent missing checkpoint hashes or full-precision export values.

For the exact original CSV/JSON files and verified checkpoint, import `scene_only_check.zip` with `python scripts/import_scene_only.py ~/Downloads/scene_only_check.zip`. The importer supplies the original `check_summary.json`. The plot and all measured values are from the notebook, not a new evaluation. See the [updated report](../../../../REPORT.md).
