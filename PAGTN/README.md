# PAGTN

This directory contains the PAGTN multi-task and single-task models and the evaluation code for the revised GCRI-MTL manuscript.

| Directory | Contents |
| --- | --- |
| [`src/multi_task/`](src/multi_task/) | Eight-output PAGTN model, masked loss, data loading, and graph preparation. |
| [`src/single_task/`](src/single_task/) | Endpoint-specific PAGTN model, data loading, and graph preparation. |
| [`src/notebooks/`](src/notebooks/) | Dataset preprocessing and characterization. |
| [`src/evaluation/`](src/evaluation/) | Nested CV, fixed-configuration and structural comparisons, random-forest baselines, source holdouts, matched LOTO, and prediction diagnostics. |
| [`src/external_validation/`](src/external_validation/) | External-panel training, prediction, and paired scoring. |

## Reproducing the results

The nested workflow selects configurations on inner-validation data within each outer fold. The selected models are trained from three seeds, and their outer-test predictions are averaged before scoring. [Nested tuning](src/evaluation/nested_review_v1/) · [Final training](src/evaluation/nested_final_v1/)

To recalculate Table 5, supply the semi-nonpolar and polar Van den Dool and Kratz scoring CSVs and the reference-mixture measurements. The scorer takes local paths and writes the results as CSV. [Table 5 scorer](src/external_validation/score_panels.py)

The settings are stored beside the evaluation scripts and are shared with DeepGCN-RT where applicable. [Nested candidate list](src/evaluation/nested_review_v1/candidates.json) · [Fixed comparison settings](src/evaluation/fixed_structural_v2/fixed_config.json)

To rerun training, use the original labeled development CSVs and split JSONs. The reproduction guide lists those inputs and the graph preparation commands. [Reproduction guide](../reproduction/README.md)
