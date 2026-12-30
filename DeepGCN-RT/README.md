# DeepGCN-RT

This directory contains the DeepGCN-RT source for the main nested comparison of single-task and multi-task learning.

| Directory | Contents |
| --- | --- |
| [`src/gcri/`](src/gcri/) | Single-task data loading and graph preparation. |
| [`src/gcri_mtl/`](src/gcri_mtl/) | Multi-task model, data loading, and graph preparation. |
| [`src/nested_review_v1/`](src/nested_review_v1/) | Fold-specific candidate training and Optuna study management. |
| [`src/upstream/`](src/upstream/) | DeepGCN-RT model, layers, and molecular graph features. |

The final nested refits and the fixed-configuration comparison use the shared workflows under PAGTN. [Nested trainer](../PAGTN/src/evaluation/nested_final_v1/train_deepgcn_final.py) · [Fixed-configuration trainer](../PAGTN/src/evaluation/fixed_structural_v2/train_deepgcn_fixed.py)

DeepGCN-RT used the same labeled data and molecule splits as PAGTN. Its
environment also included OGB 1.3.6 and Loguru 0.7.3. [Package versions](../PAGTN/README.md) · [Shared candidate list](../PAGTN/src/evaluation/nested_review_v1/candidates.json) · [Splits and settings](../prediction_resource/nested_cv_reproducibility/) · [Python wrapper](python.sh)

[Upstream documentation](UPSTREAM_README.md) · [Historical upstream environment](configs/upstream_environment.yaml) · [License](LICENSE.md) · [Upstream revision](UPSTREAM_COMMIT)
