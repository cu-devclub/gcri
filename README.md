# GCRI

GCRI is an eight-endpoint graph-learning framework for predicting gas
chromatographic retention indices from partially labeled molecular data. The
endpoints combine Kovats and Van den Dool and Kratz indices with nonpolar,
semi-nonpolar, midpolar, and polar stationary-phase categories.

## Repository scope

This branch contains the source used for the manuscript's matched STL--MTL
experiments:

- `PAGTN/`: the primary PAGTN-based GCRI-MTL implementation, matched PAGTN-STL
  models, final leave-one-task-out analysis, prediction-resource utilities,
  and curated analysis notebooks.
- `DeepGCN-RT/`: the matched no-pruning DeepGCN-RT STL and MTL workflows and
  the required upstream DeepGCN-RT model implementation. See the separate
  [STL](DeepGCN-RT/src/gcri/README.md) and
  [MTL](DeepGCN-RT/src/gcri_mtl/README.md) workflow guides.
- `prediction_resource/`: the released 45,718-molecule, eight-endpoint
  prediction workbook and its interpretation notes.

Only the active manuscript source is included. Historical experiments,
superseded scripts, scheduler logs, databases, checkpoints, W&B files, raw or
processed datasets, and generated outputs other than the released prediction
workbook are excluded.

## Reproducibility

The two backbone families use common molecule-level assignments and endpoint
definitions for controlled within-backbone comparisons. Architecture-specific
encoders, losses, optimizers, schedulers, and selected hyperparameters remain
separate. The selected DeepGCN-RT configurations are provided in
[`DeepGCN-RT/configs/deepgcn_noprune_v2_selected_configs.json`](DeepGCN-RT/configs/deepgcn_noprune_v2_selected_configs.json);
the model-specific READMEs identify the preparation, tuning, outer-test,
external-evaluation, aggregation, and audit entry points used in the study.

Data paths and cluster settings are deployment-specific and must be supplied
locally. No credentials or private data are stored in this repository.

## Prediction resource

`prediction_resource/GCRI_MTL_8Task_RI_Predictions_v1.xlsx`
contains 365,744 model-generated RI values, including 308,792
compound--endpoint combinations without curated measurements. The workbook
also provides the fold used for molecule-excluded prediction, maximum
Tanimoto similarity to the applicable inner-training pool, and a separate
`prediction_diagnostics` worksheet containing descriptive endpoint-specific
training-range flags. See the
[prediction-resource notes](prediction_resource/README.md) for interpretation
and provenance details.

## Endpoint order

Presentation and exported summaries use nonpolar, semi-nonpolar, midpolar,
and polar order for Kovats indices, followed by the same order for Van den
Dool and Kratz indices.
