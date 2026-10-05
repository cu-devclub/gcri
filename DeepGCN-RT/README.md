# DeepGCN-RT implementation for GCRI

This directory contains the active DeepGCN-RT source used for the matched
eight-task robustness analysis in the GCRI manuscript. The reported results
use the isolated no-pruning V2 protocol for both multi-task learning (MTL) and
eight independently tuned single-task learning (STL) models. They must not be
mixed with the historical, median-pruned V1 studies.

## Source layout

```text
src/
|-- gcri/       matched endpoint-specific STL workflow
|-- gcri_mtl/   matched eight-endpoint MTL workflow
`-- upstream/   preserved DeepGCN-RT model implementation
```

- [Matched DeepGCN-STL workflow](src/gcri/README.md)
- [Matched DeepGCN-RT MTL workflow](src/gcri_mtl/README.md)
- [Curated source inventory](src/ACTIVE_MANUSCRIPT_SOURCE.md)
- [Frozen selected configurations](configs/deepgcn_noprune_v2_selected_configs.json)

`UPSTREAM_COMMIT` records the preserved upstream revision. The README under
`src/upstream/` is the original model documentation; the two GCRI workflow
guides above are authoritative for the manuscript experiments.

## Data and environment

The DeepGCN workflows consume the curated eight-task CSV files and immutable
molecule-level split JSON files prepared by PAGTN. These deployment-specific
data files are not redistributed in this source repository. Their expected
locations are resolved through `--pagtn-root`; generated graph caches are
written beneath `--cache-root`.

The preserved upstream environment specification is
`src/upstream/environment.yaml`. From this directory, invoke Python entry
points through `./python.sh` so that `src/gcri`, `src/gcri_mtl`, and
`src/upstream` are placed on `PYTHONPATH`. Set `GCRI_PYTHON` when a Python
executable other than `python` is required.

## Reported protocol

- TPE used seed 72, 20 startup trials, multivariate sampling, and 48 expected-
  improvement candidates.
- Optuna pruning was disabled; normal model early stopping remained enabled.
- MTL and each of the eight STL endpoints reached 30 completed trials before
  their selected configurations were frozen.
- Finalization rejected studies with `RUNNING`, `WAITING`, or `PRUNED` trials;
  failed infrastructure attempts were retained in the study history.
- Every reported outer-test fold started from fresh initialization, used the
  fixed inner-training and inner-validation partitions, and was evaluated once
  on the terminal outer-test partition.
- Exported presentation order is NP, SNP, MP, and P for Kovats, followed by
  NP, SNP, MP, and P for Van den Dool and Kratz indices.

Datasets, caches, checkpoints, Optuna databases, scheduler logs, W&B files,
historical recovery scripts, and generated outputs are intentionally excluded.
