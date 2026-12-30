# DeepGCN-RT multi-task workflow

This page documents an earlier workflow. See the
[revised fold-specific tuning and matched LOTO records](../../../prediction_resource/nested_cv_reproducibility/README.md)
for the analyses in the revised manuscript.

This directory contains the matched eight-endpoint MTL workflow used for the
DeepGCN-RT robustness analysis. The original molecular features, residual
edge-aware GCN layers, AttentiveFP/GRU readout, optimizer, scheduler, and
SmoothL1 objective are retained. The regression output is widened to eight
tasks, and unobserved labels are masked.

The manuscript results use the isolated `pagtn-matched-noprune` V2 study. Its
selected configuration has 8 encoder layers, hidden dimension 128, dropout
0.1, learning rate `1e-3`, batch size 32, zero weight decay, and equal task
weighting. The machine-readable study metadata and selected configuration are
in [`../../configs/deepgcn_noprune_v2_selected_configs.json`](../../configs/deepgcn_noprune_v2_selected_configs.json).

## Active entry points

- `prepare_mtl_graphs.py`: prepare the partially labeled graph dataset.
- `initialize_mtl_study.py`: initialize the isolated no-pruning tuning study.
- `tune_mtl_optuna.py`: run one tuning trial with checkpoint/resume support.
- `finalize_mtl_tuning.py`: freeze the study only after the required completed
  trials and absence of active or pruned trials.
- `train_mtl_outer_test_cv.py`: train and evaluate a frozen configuration on
  one terminal outer-test fold.
- `audit_mtl_setup.py`: verify the controlled protocol before training.
- `gcri_mtl.py`: shared model, loss, and training utilities.

The workflow uses the fixed molecule-level partitions shared with the matched
STL comparison. Public exports use NP-K, SNP-K, MP-K, P-K, NP-VDK, SNP-VDK,
MP-VDK, and P-VDK presentation order. Internal task identifiers retain
`SP-KV` and `SP-VAN` for compatibility. Every reported fold starts from fresh
initialization and uses the frozen selected configuration; no pretrained
weights are loaded.

For each outer fold, weights are fitted on the inner-training partition,
checkpoint selection uses unweighted macro MAE over the eight endpoints on the
inner-validation partition, and the selected checkpoint is evaluated once on
the terminal outer-test partition. The corresponding endpoint-specific
comparator is documented in [`../gcri/README.md`](../gcri/README.md).

Datasets, graph caches, checkpoints, Optuna databases, W&B files, logs, and
generated predictions are intentionally excluded from the repository.
