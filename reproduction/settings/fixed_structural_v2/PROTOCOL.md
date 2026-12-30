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

## Aggregation

1. Compute endpoint MAE separately in each outer fold and summarize the five
   fold values as mean plus or minus sample SD.
2. Compute the unweighted eight-endpoint macro-MAE within each fold, then its
   mean and sample SD across folds.
3. Repeat the macro summary after excluding both Midpolar endpoints.
4. Compute micro-MAE by pooling all observed out-of-fold absolute errors.
5. Compute paired STL-minus-MTL differences from matched OOF
   predictions. Resampling and interval settings must be identical between the
   primary and Morgan-cluster analyses.
6. Treat the five outer folds, not individual molecules or training updates,
   as the fold-level performance replicates. This secondary analysis does not
   quantify initialization variability.

## Execution gates

1. Validate protocol/config hashes, datasets, split integrity, endpoint counts,
   graph caches, imports, source compilation, and shell syntax.
2. Build and validate endpoint-specific manifests in a new isolated namespace.
3. Run a disposable CPU functional smoke test.
4. When a GPU is available, run a separate disposable GPU smoke test followed
   by exactly one real canary. Verify online W&B, parameters, at least one
   completed epoch, GPU memory, and best/resumable checkpoints.
5. Default to one GPU allocation at a time. Do not release production jobs
   until the canary passes.

The project filesystem is mounted `noexec` on compute nodes. Submit each stage
through `bash jobs/fixed_structural_v2/submit_stage.sh <stage>`; the helper uses an explicit Bash
wrapper, verifies the preceding gate, and limits the production array to one
active GPU allocation. Inspect the smoke allocation before submitting the
canary, and inspect the canary's W&B run, logs, checkpoints, timing, and GPU
memory before submitting `production`.

No GPU job is submitted during preparation.

The disposable one-epoch GPU smoke, real canary, and production runs use one
`3g.20gb` GPU slice. In the disposable smoke, the full PAGTN process used
approximately 8.8 GB at peak and DeepGCN--RT used substantially less, while
both backbones completed an epoch in approximately 43 seconds. This left an
adequate memory and wall-time margin for the 200-epoch maximum. The allocation
is held constant across backbones and STL/MTL arms.
