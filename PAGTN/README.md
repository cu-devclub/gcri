# PAGTN

This directory contains the PAGTN multi-task and single-task models and the workflows used to train them in the revised GCRI-MTL manuscript.

| Directory | Contents |
| --- | --- |
| [`src/multi_task/`](src/multi_task/) | Eight-output PAGTN model, masked loss, data loading, and graph preparation. |
| [`src/single_task/`](src/single_task/) | Endpoint-specific PAGTN model, data loading, and graph preparation. |
| [`src/evaluation/`](src/evaluation/) | Configuration selection, final training, and analysis. |
| [`src/external_validation/`](src/external_validation/) | External-panel training, inference, scoring, and repeatability. |
| [`src/notebooks/`](src/notebooks/) | Dataset preprocessing and characterization. |

## Retraining the models

The nested workflow selects configurations on inner-validation data within each outer fold. The selected models are trained from three seeds, and their outer-test predictions are averaged before scoring. [Nested tuning](src/evaluation/nested_review_v1/) · [Final training](src/evaluation/nested_final_v1/)

Both backbones use the same candidate settings file. [Nested candidate list](src/evaluation/nested_review_v1/candidates.json)

The training environment used Python 3.9.7, PyTorch 2.4.0, DGL 2.4.0 with
CUDA 12.1, DGL-LifeSci 0.3.2, Lightning 2.5.0.post0, Optuna 4.6.0, and RDKit
2024.3.2. Install the matching CUDA builds of PyTorch and DGL for your
platform. The [environment record](requirements.txt) lists the Python
package versions.

[Retraining](../README.md#retraining) · [Analysis](../README.md#analysis)
