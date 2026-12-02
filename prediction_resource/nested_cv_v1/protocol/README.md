# Nested cross-validation reproducibility inputs

This directory records the validated fivefold graph-model comparison in the revised manuscript. It contains archive-exact fold assignments and candidate settings and a portable manifest of all selected configurations. The earlier prediction workbook has its own provenance. Dataset CSVs are referenced by filename and SHA-256 digest. Split row IDs are zero-based and depend on the original CSV row order.

- `data/splits/mtl8_full_k5_seed72.json` is the original outer assignment, with base seed 72 and selected random state 1231.
- `data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json` preserves the five outer-test assignments and records the inner training and validation partitions. The inner random states are 72 through 76 in fold order. Inner validation is 20% of outer development. The eight files in `single_tasks` project these memberships onto the observed rows for each endpoint.
- `candidates.json` contains ten prespecified candidates per backbone and model in each fold. Candidate training and Optuna bookkeeping used seed 72. All candidates were enqueued in advance. Epoch-level early stopping was enabled with a nonpruning Optuna study.
- `selected_configurations.json` lists 90 fit selections and the corresponding configurations and seeds for 270 refits. It identifies the chosen candidate, the resolved model and training settings, the selection criterion and measured validation MAE, and the hashes of the archive inputs and original training sources.
- `SHA256SUMS` checks the files in this directory.

## Selection and scoring

Each backbone selected configurations separately within each fold for each of eight STL endpoints and the MTL model. STL used its endpoint inner-validation MAE. MTL used unweighted macro-MAE over the eight inner-validation endpoints. Fitting and checkpoint selection used the inner training and inner validation partitions, respectively. The outer-test fold was reserved for evaluation.

The chosen models were freshly initialized with seeds 72, 172 and 272, retaining the inner partitions. The three outer-test predictions for each molecule and endpoint were averaged before calculating errors. Endpoint and macro-MAE summarize the five outer folds. Pooled micro-MAE uses all observed held-out labels. The paired STL minus MTL endpoint intervals use 10,000 pooled molecule bootstrap replicates via NumPy `default_rng(72)`, sharing resampling weights across endpoints and both backbones.

## Molecular similarity and loss

Endpoint-specific molecular similarity uses RDKit 2025.03.5 binary Morgan bit vectors and Tanimoto similarity. The generator settings are radius 2, 2,048 bits, chirality disabled, count simulation disabled and defaults for all other parameters.

DeepGCN-RT uses Smooth L1 with beta = 1.0 RI unit. The pinned STL implementation calls `nn.SmoothL1Loss(reduction="mean")`. The pinned MTL implementation calls `functional.smooth_l1_loss(..., reduction="none")` before masking and aggregation. These calls use the verified PyTorch 2.4.0+cu121 default beta.
