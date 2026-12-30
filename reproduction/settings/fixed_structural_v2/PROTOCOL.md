# Fixed-capacity structural-sensitivity comparison (V2, seed 72)

## Scientific purpose

Separate the effect of shared supervision from configuration and structural-
overlap effects. Within each backbone, STL and MTL use the same encoder and
optimization settings. The experiment is run on both the primary molecule-
disjoint partitions and the Morgan-cluster-disjoint partitions. This is a
fixed-configuration sensitivity analysis, not a hyperparameter-tuning study.

## Frozen configuration

- Protocol tag: `FIXED_C4_STRUCTURAL_V2_SEED72`.
- Candidate: prespecified candidate 4 from `nested_review_v1/candidates.json`.
- PAGTN: 3 layers, hidden dimension 256, dropout 0.2, learning rate 3e-4,
  StepLR step 70 and gamma 0.5, MSE objective.
- DeepGCN--RT: 8 layers, hidden dimension 200, dropout 0.2, learning rate
  3e-4, cosine warm restarts with T0=200, SmoothL1 objective.
- MTL task weights: equal for all eight endpoints.
- Batch size 32, weight decay 0, 50--200 epochs, patience 30, and minimum
  improvement 0.001.
- Initialization seed: 72. This secondary sensitivity analysis uses one
  prespecified initialization; retraining variability is evaluated separately
  in the primary nested comparison and the LOTO analysis.
- STL differs from MTL only in output dimensionality and masked joint
  supervision within a backbone; the encoder and optimization settings are
  fixed and identical.

## Immutable data and partitions

- Dataset SHA-256:
  `b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b`.
- Primary nested split SHA-256:
  `03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0`.
- Morgan-cluster nested split SHA-256:
  `2a960a9bb3680c5fbe2f776c80d9ad8346edd3772cd3775983aeb9a2305b8381`.
- Endpoint-specific STL manifests are deterministically derived by molecular
  identity from each combined-dataset split. They must reproduce the exact
  combined-partition endpoint counts before any GPU run.

## Workload

For each of two split schemes and two backbones, train one MTL model and eight
STL models in each of five folds using seed 72: 180 training runs total.
Every run writes its configuration, split/config hashes, validation history,
best and resumable checkpoints, outer-test predictions, metrics, runtime, and
peak GPU memory. W&B online initialization is mandatory.

## Training

In the restored source workspace, use `build_endpoint_splits.py` to derive
the STL splits for each scheme and `build_run_manifest.py` to list the fits.
Run `preflight.py` to check the inputs. Start the fits with
`train_pagtn_fixed.py` or `train_deepgcn_fixed.py` in the matching Python
environment. Use `--help` to see the split, cache, output, and checkpoint
arguments. The original GPU runs used one 20 GB A100 slice per fit.
