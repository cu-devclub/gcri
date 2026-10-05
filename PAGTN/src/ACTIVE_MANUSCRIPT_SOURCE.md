# Active eight-task manuscript source

This directory contains the current PAGTN code and notebooks used for the
eight-task manuscript. Historical, exploratory, superseded k-fold, recovery,
task-weight-ablation, and earlier leave-one-task-out files are retained on the
compute server but intentionally excluded from this public branch.

Current workflow directories:

- `multi_task/`: PAGTN MTL tuning, outer-test CV, external evaluation, and
  prediction-resource code.
- `single_task/`: matched PAGTN STL tuning, outer-test CV, and external
  evaluation code.
- `task_transfer_outer_cv_v2/`: final leave-one-task-out analysis.
- `notebooks/`: curated notebooks used for the updated eight-task manuscript.
