# PAGTN implementation of GCRI

This directory contains the active PAGTN source used for the eight-task GCRI
manuscript. It supports masked multi-task learning from incomplete endpoint
labels and architecture-matched single-task models.

## Source layout

```text
src/
|-- multi_task/                 MTL preparation, tuning, outer-test CV,
|                               external inference, and prediction resources
|-- single_task/                matched endpoint-specific STL workflows
|-- task_transfer_outer_cv_v2/  final leave-one-task-out analysis
`-- notebooks/                  curated manuscript analysis notebooks
```

The public endpoint labels are NP-K, SNP-K, MP-K, P-K, NP-VDK, SNP-VDK,
MP-VDK, and P-VDK. Presentation order is nonpolar, semi-nonpolar, midpolar,
and polar, with Kovats endpoints followed by Van den Dool and Kratz endpoints.
Internal task identifiers retain `SP-KV` and `SP-VAN` for compatibility with
the frozen datasets and checkpoints.

## Main workflows

- `src/multi_task/optuna_multi_task_8task.py`: PAGTN MTL hyperparameter tuning.
- `src/multi_task/main_8task_outer_test_cv.py`: final MTL outer-test folds.
- `src/single_task/optuna_single_task_8task.py`: endpoint-specific STL tuning.
- `src/single_task/main_single_task_8task_outer_test_cv.py`: final STL folds.
- `src/multi_task/final_train_90_10.py` and
  `src/single_task/final_train_stl_90_10.py`: leakage-controlled external-panel
  training.
- `src/task_transfer_outer_cv_v2/`: final leave-one-task-out protocol,
  training, verification, and aggregation.
- `src/multi_task/add_prediction_diagnostics_to_workbook.py`: adds fold-specific
  molecular-similarity and descriptive RI-range diagnostics to the released
  prediction workbook.

See `src/ACTIVE_MANUSCRIPT_SOURCE.md` and `src/notebooks/README.md` for the
curated source inventory. Python dependencies are listed in `requirements.txt`.

Datasets, graph caches, checkpoints, Optuna databases, logs, W&B files, and
generated outputs are intentionally excluded from version control.
