# Matched DeepGCN-STL workflow

This page documents an earlier workflow. See the
[revised fold-specific tuning and matched LOTO records](../../../prediction_resource/nested_cv_reproducibility/README.md)
for the analyses in the revised manuscript.

This directory contains the endpoint-specific DeepGCN-STL workflow used as
the architecture-matched comparator for DeepGCN-RT MTL in the GCRI manuscript.
One scalar-output model is tuned and trained independently for each of the
eight GC-RI endpoints. The workflow retains the DeepGCN-RT molecular features,
residual edge-aware graph-convolutional encoder, AttentiveFP/GRU readout,
SmoothL1 training objective, Adam optimizer, and cosine warm-restart schedule.

The reported comparator is **DeepGCN-STL matched**, produced by the isolated
`pagtn-matched-noprune` V2 studies. The older broadly tuned and median-pruned
studies are historical and are not the source of the manuscript results.

## Active entry points

- `prepare_gcri_graphs.py`: build and hash the endpoint-specific DeepGCN graph
  caches from the curated PAGTN CSV files and split manifests.
- `manage_gcri_matched_studies.py`: initialize isolated endpoint studies and
  inspect or recover incomplete trials.
- `audit_matched_stl_setup.py`: compare the STL protocol with its intended
  matched reference before GPU training.
- `tune_gcri_optuna.py`: execute an endpoint-specific Optuna trial with
  checkpoint/resume support.
- `finalize_gcri_optuna.py`: freeze all endpoint studies only after the
  required completed-trial and state checks pass.
- `preflight_outer_test_cv.py`: validate caches, splits, selected
  configurations, and output namespaces before final folds.
- `train_stl_outer_test_cv.py`: train one endpoint and outer fold from fresh
  initialization using the frozen selected configuration.
- `verify_outer_test_run.py`: audit a terminal fold and its predictions.
- `aggregate_outer_test_cv.py`: combine verified fold outputs.
- `corrected_outer_test_analysis.py`: calculate paired STL--MTL effects and
  molecule-level bootstrap intervals from pooled outer-test predictions.
- `plot_corrected_delta_mae.py` and `combine_pagtn_deepgcn_results.py`: create
  the manuscript comparison outputs.

## Tuning and model selection

Each endpoint used its own immutable tuning split and isolated SQLite study.
The no-pruning V2 studies used TPE with seed 72, 20 startup trials,
multivariate sampling, and 48 expected-improvement candidates. The search
space was:

- layers: `{3, 5, 8, 16}`;
- hidden dimension: `{64, 128, 200, 256}`;
- dropout: `{0.1, 0.2, 0.3}`;
- learning rate: `{1e-4, 3e-4, 5e-4, 1e-3}`;
- batch size: `32` and weight decay: `0` (fixed).

Every endpoint reached 30 `COMPLETE` trials with no `RUNNING`, `WAITING`, or
`PRUNED` trials before finalization. Validation MAE selected the endpoint
configuration. The exact selected parameters and study-state counts are in
[`../../configs/deepgcn_noprune_v2_selected_configs.json`](../../configs/deepgcn_noprune_v2_selected_configs.json).

## Fivefold outer-test evaluation

The endpoint-specific data inherit the same molecule assignments used by
PAGTN and DeepGCN-RT MTL. For each of five folds, model weights are fitted on
the inner-training partition, early stopping and checkpoint selection use only
the inner-validation partition, and the selected checkpoint is evaluated once
on the terminal outer-test fold. Each endpoint-fold run starts from fresh
initialization; no pretrained weights are loaded.

The internal task tuple is preserved for compatibility. Public presentation
and exported summaries use `NP-K, SNP-K, MP-K, P-K, NP-VDK, SNP-VDK, MP-VDK,
P-VDK`.

## Invocation

Run entry points from the `DeepGCN-RT` directory through `./python.sh`, for
example:

```bash
./python.sh src/gcri/prepare_gcri_graphs.py \
  --pagtn-root ../PAGTN \
  --cache-root data/processed/gcri_graphs \
  --task all
```

Tuning and outer-test commands additionally require explicit study, storage,
split, selected-configuration, and output paths. Use `--help` on the relevant
entry point and keep V2 studies and outputs in namespaces separate from all
historical protocols.

Datasets, graph caches, checkpoints, Optuna databases, W&B files, logs, and
generated predictions are intentionally excluded from the repository.
