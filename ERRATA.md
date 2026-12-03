# Metric corrections

In the manuscript snapshot, the reported **Final** percentages below are correct.
Some **Old** and **New** values need the following corrections, obtained by
recounting the saved predictions with the actual base/arriving class order.
The DeepShip query-only PIQ and BADGE rows do not change.

| Dataset | Update | Old: printed → corrected | New: printed → corrected |
| --- | --- | --- | --- |
| DeepShip | PIQ + expansion | 65.38 → 66.32 | 51.17 → 50.21 |
| ESC-50 | PIQ, human labels only | 88.69 → 87.81 | 73.08 → 73.27 |
| ESC-50 | PIQ + expansion | 88.18 → 87.64 | 74.22 → 74.36 |

All values are percentages, not percentage-point changes. See `recount.py`
for per-trajectory scoring and `results/` for the corresponding predictions.
