# Notebook inventory

These notebooks document the updated eight-task manuscript analyses. They are
grouped by analytical role rather than by their original local directory.
Stored execution outputs and execution metadata were removed for the public
source release; code and markdown cells were retained.

Environment-specific inputs are configured through the variables documented
in the relevant notebook, including `GCRI_PROJECT_ROOT`,
`GCRI_PREPROCESSING_DIR`, `GCRI_EXTERNAL_DATA_DIR`, `GCRI_EXTERNAL_OUTPUT_DIR`,
`NIST_HTML_DIR`, and `PAGTN_ROOT`.

## 01_preprocessing

- `nist_mulit_ri_preprocessing_notebook.ipynb`: NIST WebBook RI parsing and
  preprocessing workflow.
- `midpolar_ri_cleaning_paper_aligned.ipynb`: literature-derived midpolar RI
  curation aligned with the manuscript rules.
- `combine_nist_midpolar_8task_with_legacy_no_external.ipynb`: assembly of the
  final eight-task development dataset with external-panel exclusions.
- `RDKit_Group_Detection.ipynb`: dominant structural-fragment assignments.

## 02_dataset_characterization

- `Dataset_characterization_8tasks.ipynb`: endpoint counts, label
  completeness, and RI distributions.
- `CorrelationPlot_TrainDataset_8tasks_SI.ipynb`: task overlap and correlation
  analysis used for supplementary material.

## 03_pagtn_analysis (earlier outer-test comparison)

- `PAGTN_8Task_OOF_Analysis.ipynb`: eight-task PAGTN outer-test summaries and
  plots.
- `PAGTN_8Task_Functional_Group_Analysis.ipynb`: supporting functional-group
  analysis.

## 04_external_validation

- `01_prepare_new_external_compounds_smiles_and_merge.ipynb`
- `02_compare_external_compounds_with_nist_and_filter.ipynb`
- `03_review_external45_paired_analysis.ipynb`
- `45_compound_external_validation_analysis.ipynb`

These notebooks document external-panel preparation, leakage screening, and
the paired 45-compound analysis.

## 05_prediction_resource (earlier workbook)

- `8_tasks_ExpandedDataset_NIST_Webbook_GCRI_MTL_OOF_predictions_fresh.ipynb`:
  wrapper for the molecule-excluded eight-endpoint prediction resource.

## 06_loto (earlier task-removal analysis)

- `task_transfer_heatmap_review.ipynb`: review notebook for the earlier
  leave-one-task-out transfer matrix. The audited protocol and aggregation
  source is in `../task_transfer_outer_cv_v2/`.
