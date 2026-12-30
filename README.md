# GCRI

GCRI-MTL predicts gas chromatographic retention indices (RIs) from partially labeled molecular data. The eight endpoints combine Kováts and Van den Dool and Kratz indices with nonpolar, semi-nonpolar, midpolar, and polar stationary-phase categories.

## Retraining

See the [PAGTN](PAGTN/README.md) and [DeepGCN-RT](DeepGCN-RT/README.md) model
guides for dependencies. Set up a new workspace from the repository root
with Python 3.9 or later.

```sh
python PAGTN/src/prepare_source_tree.py ../gcri-run
python -m zipfile -e training_inputs/gcri_training_inputs_v1.zip ../gcri-run
```

The [training input bundle](training_inputs/gcri_training_inputs_v1.zip)
contains the labeled development CSVs and split JSONs for nested CV, the
fixed comparison, and the random-forest baselines. The
[split workbook and settings](prediction_resource/nested_cv_reproducibility/README.md)
document the assignments.

In the new workspace, build graph caches using `featurize_data_8task.py` and
`featurize_single_task_8task.py` for PAGTN, or `prepare_mtl_graphs.py` and
`prepare_gcri_graphs.py` for DeepGCN-RT. Use the matching training environment
and sign in with `wandb login` for workflows that require online tracking.

For nested CV, initialize studies with `study_inventory.py`, run
`tune_pagtn_nested.py` and `tune_deepgcn_nested.py` for the selected model
and fold, then finalize the studies. Use `prepare_manifest.py` to create the
final-fit manifest and `run_one.py` to train each entry. The launcher uses
Linux, a PAGTN environment at `PAGTN/venv`, and the DeepGCN-RT interpreter
selected by `GCRI_PYTHON`. Each script accepts `--help` for its options.

The [PAGTN evaluation source](PAGTN/src/evaluation/) also contains the
fixed-configuration, forest, matched LOTO, and source-holdout trainers. Source
holdouts require the retained measurements and publication crosswalk. The
[external-panel trainers](PAGTN/src/external_validation/) require the screened
development data, panel-specific splits, and frozen configurations.

## Data and predictions

- The prediction resource contains 365,744 model-generated RI values across 45,718 molecules and eight endpoints, with endpoint-specific diagnostics. [Prediction resource](prediction_resource/README.md)
- The provenance tables link individual retained NIST and midpolar measurements to the curated targets. [Data provenance](data_provenance/)
- The external reference-mixture records document analyte retention times, alkane brackets, and measurement exclusions. [External measurements](external_validation/External_RI_reference_mixture_measurements.csv)
