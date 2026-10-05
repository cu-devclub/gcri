# Active eight-task manuscript source

This directory contains the current DeepGCN-RT code used for the matched
eight-task robustness analysis. Historical k-fold, exploratory first-30,
recovery, reproduction-test, and superseded files are retained on the compute
server but intentionally excluded from this public branch.

Current workflow directories:

- `gcri/`: matched STL tuning and final outer-test CV workflow; see
  `gcri/README.md`.
- `gcri_mtl/`: matched MTL tuning and final outer-test CV workflow; see
  `gcri_mtl/README.md`.
- `upstream/`: required DeepGCN-RT model implementation.
