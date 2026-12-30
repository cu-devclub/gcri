# PAGTN

This directory contains the PAGTN multi-task and single-task models and the workflows used to train them in the revised GCRI-MTL manuscript.

| Directory | Contents |
| --- | --- |
| [`src/multi_task/`](src/multi_task/) | Eight-output PAGTN model, masked loss, data loading, and graph preparation. |
| [`src/single_task/`](src/single_task/) | Endpoint-specific PAGTN model, data loading, and graph preparation. |
| [`src/notebooks/`](src/notebooks/) | Dataset preprocessing and characterization. |
| [`src/evaluation/`](src/evaluation/) | Nested CV, fixed-configuration and structural comparisons, random-forest baselines, source holdouts, and matched LOTO training. |
| [`src/external_validation/`](src/external_validation/) | External-panel training and inference. |

## Retraining the models

The nested workflow selects configurations on inner-validation data within each outer fold. The selected models are trained from three seeds, and their outer-test predictions are averaged before scoring. [Nested tuning](src/evaluation/nested_review_v1/) · [Final training](src/evaluation/nested_final_v1/)

The settings are stored beside the evaluation scripts and are shared with DeepGCN-RT where applicable. [Nested candidate list](src/evaluation/nested_review_v1/candidates.json) · [Fixed comparison settings](src/evaluation/fixed_structural_v2/fixed_config.json)

The training environment used Python 3.9.7, PyTorch 2.4.0, DGL 2.4.0 with CUDA 12.1, DGL-LifeSci 0.3.2, Lightning 2.5.0.post0, and Optuna 4.6.0. Use the labeled CSVs and split JSONs listed in the main README. [Environment record](requirements.txt) ? [Retraining](../README.md#retraining)
