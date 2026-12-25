# Measured results

The JSON and CSV summaries are extracted from the uploaded executed notebooks. The export adds original experiment outputs grouped by detector, tracking, dataset, activity (baseline/generalization/ablation), integration and extended evaluation. Plots in `docs/assets/` come from notebook outputs; the two architecture diagrams are explanatory.

See [REPORT.md](../../REPORT.md) for protocol and limitations. The 188 held-out and 52 balanced figures are not independent benchmarks; the latter is a subset of the former.

The follow-up [activity comparison](activity/comparison/) contains the scene-only checkpoint replay and paired variant tables. Its notebook-display CSVs are rounded; the verified Colab export replaces them with full-precision data. Original metrics and the default classifier remain unchanged.
