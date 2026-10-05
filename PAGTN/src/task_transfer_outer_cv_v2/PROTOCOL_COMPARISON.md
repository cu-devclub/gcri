# Protocol comparison: corrected full PAGTN-MTL versus corrected LOTO V2

| Factor | Corrected full PAGTN-MTL | Corrected LOTO V2 |
|---|---|---|
| Dataset | 45,718-molecule development table | Identical SHA-256 |
| Outer folds | `outer_test_cv_v1/mtl8_outer_test_k5_seed72.json` | Identical SHA-256 |
| Fold partitions | Inner train / inner validation / terminal outer test | Identical molecule IDs |
| Hyperparameter source | Best of earliest 30 COMPLETE PAGTN-MTL trials | Same frozen configuration; no retuning |
| Molecular graph/cache | PAGTN, path length 5 | Identical |
| Encoder/output shape | PAGTN with eight outputs | Identical |
| Batch size | 32 | 32 |
| Epoch rules | maximum 200, minimum 50 | Identical |
| Early stopping | patience 30, delta 0.001 | Identical |
| Optimizer/scheduler | Adam plus StepLR | Identical |
| Initialization seed | 72 | 72 |
| Task weights | Square-root inverse-size weights | Retained weights identical; one source weight is zero |
| Checkpoint criterion | Macro inner-validation MAE over eight endpoints | Macro inner-validation MAE over seven retained endpoints |
| Reported predictions | Terminal outer-test predictions | Same terminal outer-test molecules |
| Outer-test use in selection | None | None |
| Optuna study/database | Frozen historical study only | Not applicable: no new tuning study or database |
| Output namespace | `mtl8_outer_test_cv_first30_v2` | `task_transfer_outer_cv_v2` |
| W&B project | Full-model outer-test project | New `GCRI-PAGTN-Task-Transfer-OuterTest-CV-V2` project |

The checkpoint criterion must exclude the omitted endpoint because its output
head receives no supervised gradient. This is declared rather than hidden.
Accordingly, the analysis estimates the marginal effect of omitting a source
endpoint from the complete training-and-selection pipeline. It is not a causal
decomposition of one fixed checkpoint.

The old `task_transfer_xai_v1` outputs, code, logs, and W&B runs are historical
and must not be mixed with this corrected outer-test analysis.
