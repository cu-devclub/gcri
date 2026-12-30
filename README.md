# GCRI

GCRI-MTL predicts gas chromatographic retention indices (RIs) from partially labeled molecular data. The eight endpoints combine Kováts and Van den Dool and Kratz indices with nonpolar, semi-nonpolar, midpolar, and polar stationary-phase categories.

## Retraining

See the [PAGTN](PAGTN/README.md) and [DeepGCN-RT](DeepGCN-RT/README.md) model
guides for dependencies. Set up a new workspace from the repository root
with Python 3.9 or later.

```sh
python PAGTN/src/prepare_source_tree.py ../gcri-run
```

The [splits and settings workbook](prediction_resource/nested_cv_reproducibility/nested_cv_splits_and_settings.xlsx)
documents the exact assignments and input checksums. To run the training
commands, extract the [original split JSONs](https://github.com/cu-devclub/gcri/blob/c8600048dbc67f2c1e97bda6028d25a6b010e65b/prediction_resource/nested_cv_reproducibility/nested_cv_splits.zip)
into the prepared workspace.

Supply the labeled development matrix at
`PAGTN/data/multi_task_8RI_NIST_midpolar_full.csv` and the eight endpoint CSVs
under `PAGTN/data/single-tasks-8task-full/` in this workspace. The CSVs must
match the workbook checksums to use the released split assignments. The
[preprocessing notebooks](PAGTN/src/notebooks/01_preprocessing/)
document how the inputs were assembled. They require the archived NIST
parsing checkpoints, curated midpolar measurements, and intermediate
datasets. Obtain authorized copies of those inputs or of the final CSVs
before running the workflow. Set the input paths in the notebooks to your
local files.

In the new workspace, build graph caches using `featurize_data_8task.py` and
`featurize_single_task_8task.py` for PAGTN, or `prepare_mtl_graphs.py` and
`prepare_gcri_graphs.py` for DeepGCN-RT. Use the matching training environment
and sign in with `wandb login` for workflows that require online tracking.

Initialize studies with `study_inventory.py initialize`. Run
`tune_pagtn_nested.py` and `tune_deepgcn_nested.py` until all ten candidates
finish in each study. Use `--trials-this-run 10` or smaller batches. Then run
`study_inventory.py finalize` with `--output` pointing to a new
`finalized_inventory.json`. The inventory command takes study directories.
Pass the finalized inventory and the two model project directories to
`prepare_manifest.py` to generate a fresh final-fit manifest. Run
`train_pagtn_final.py` or `train_deepgcn_final.py` with the configuration, split,
fold, and seed from a manifest entry. For STL, also pass the task. Use
`--help` for cache and output paths. Run DeepGCN-RT commands through
`bash DeepGCN-RT/python.sh` in the prepared workspace.

## Analysis

Use the scripts in the prepared workspace. Each CLI documents its inputs
with `--help`.

| Analysis | Source |
| --- | --- |
| Dataset characteristics and measurement variation | [Dataset notebook](PAGTN/src/notebooks/02_dataset_characterization/Dataset_characterization_8tasks.ipynb) and [curation checks](PAGTN/src/evaluation/dataset_diagnostics/) |
| Nested CV metrics, paired intervals, and training costs | [CV evaluation](PAGTN/src/evaluation/evaluate_cv.py) and [random-forest baselines](PAGTN/src/evaluation/classical_baselines_v1/) |
| Scaffold and Morgan-cluster splits | [Partition checks](PAGTN/src/evaluation/nested_review_v1/) and [fixed-configuration comparison](PAGTN/src/evaluation/fixed_structural_v2/) |
| Task omission and source holdouts | [Matched LOTO](PAGTN/src/evaluation/matched_loto_v1/) and [source holdouts](PAGTN/src/evaluation/source_holdout_v1/) |
| External panel preparation, scoring, and repeatability | [Preparation notebooks](PAGTN/src/notebooks/04_external_validation/) and [external validation scripts](PAGTN/src/external_validation/) |
| Endpoint-specific similarity, residuals, and interval coverage | [Prediction diagnostics](PAGTN/src/evaluation/prediction_diagnostics/) |

`evaluate_cv.py` writes the seed-averaged predictions and verification receipt
used by the prediction diagnostics. The reported Morgan similarity scores
used RDKit 2025.03.5. The notebooks use BeautifulSoup, seaborn, and openpyxl.
The midpolar audit uses PyMuPDF to check source PDFs.

For source holdouts, supply the verified publication crosswalk alongside the
retained measurements. External refits require the panel structures and
the earlier frozen configuration records. For external scoring, supply each
panel's measured RIs and model predictions alongside the published
reference-mixture CSV.

## Data and predictions

- The prediction resource contains 365,744 model-generated RI values across 45,718 molecules and eight endpoints, with endpoint-specific diagnostics. [Prediction resource](prediction_resource/README.md)
- The provenance tables link individual retained NIST and midpolar measurements to the curated targets. [Data provenance](data_provenance/)
- The external reference-mixture records document analyte retention times, alkane brackets, and measurement exclusions. [External measurements](external_validation/External_RI_reference_mixture_measurements.csv)
