# Corrected PAGTN leave-one-task-out outer-test analysis

This page documents an earlier workflow. See the
[revised fold-specific tuning and matched LOTO records](../../../prediction_resource/nested_cv_reproducibility/README.md)
for the analyses in the revised manuscript.

For source endpoint `s` and retained target endpoint `t`, this pipeline defines

`A(s -> t) = MAE_outer(-s, t) - MAE_outer(full, t)`.

Positive values mean that removing the source increased target error and are
consistent with beneficial transfer from that source. Negative values mean
that removal reduced target error and are consistent with detrimental transfer.
The diagonal is undefined because the omitted endpoint receives no training
signal and is never evaluated as a target in that ablation.

Every LOTO run uses the corrected three-way fold design:

1. fit weights on the fold-specific inner-training partition;
2. early-stop and select one checkpoint on the fold-specific inner-validation
   partition using the macro MAE of the seven retained endpoints;
3. evaluate that already selected checkpoint once on the untouched outer-test
   fold;
4. pair its outer-test errors with the corrected full PAGTN-MTL outer-test
   errors for the same endpoint and molecules.

No hyperparameter search or fold-specific retuning is performed. The selected
PAGTN-MTL configuration is the frozen best configuration among the earliest 30
Optuna trials in COMPLETE state. Tensor order is preserved, while public
exports and figures use `NP-K, SNP-K, MP-K, P-K, NP-VDK, SNP-VDK, MP-VDK,
P-VDK`.

Execution is intentionally staged. `submit_validation_stage.sh` runs the CPU
preflight, a disposable two-epoch smoke test, and exactly one full one-GPU
canary. If the unchanged canary passes, it becomes the official MP-VAN fold-0
result. Only after reviewing it should `submit_training_stage.sh` release the
remaining serial work. The production helper has 40 expected fits plus recovery
slots, resumes `last.ckpt`, and exits surplus slots before W&B initialization.

Aggregation requires all 40 ablation folds, all five corrected full-reference
folds, exact prediction identities, terminal outer-test partition labels, and
matching dataset/split hashes. It then calculates 10,000 paired molecule-level
bootstrap resamples for each of the 56 off-diagonal source-target effects.
