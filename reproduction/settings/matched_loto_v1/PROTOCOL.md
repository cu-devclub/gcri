# Matched PAGTN leave-one-task-out sensitivity analysis

The matched analysis reuses the dataset, primary molecular folds, graph cache, and five selected
PAGTN-MTL configurations from the nested graph evaluation. Each configuration
was selected using inner-validation data before this analysis. The experiment
starts both arms from fresh initialization and does not run another search.

For each omitted endpoint and fold, the two arms share the same training
molecules. A molecule must have at least one observed label among the seven
retained endpoints to enter this pool. Both arms have eight outputs. The full
model also uses any observed labels for the eighth endpoint on those molecules.
The omission arm masks that endpoint and sets its loss coefficient to zero.
The other seven coefficients are fixed at the original values. Both arms use
PAGTN's original weighted MSE, normalized by the sum of weights on observed
labels in each batch. The denominator therefore excludes the masked endpoint
in the omission arm. The comparison measures the effect of omission under
this training objective and matched pool. It does not isolate a gradient
effect with an identical denominator.

The two arms use the same seven validation endpoints for both early stopping
and checkpoint selection. The score is unweighted macro-MAE calculated from
each endpoint's full validation predictions. The original fold assignments
define all evaluation rows and labels. Both arms score the same seven retained
endpoints. Training pools can differ between omissions.

## Settings relative to the main nested PAGTN refits

| Setting | Matched LOTO |
| --- | --- |
| Model | Same pinned eight-output PAGTN architecture and settings for the selected candidate in each fold |
| Train/validation/test | Primary molecular partitions, filtered to rows with at least one retained label for the specified omission |
| Training loss | Original observed-weight-normalized masked MSE. Only the omission arm masks the eighth endpoint during training |
| Stopping and selection | Same unweighted seven-endpoint validation macro-MAE in both arms. Minimum 50 epochs, maximum 200, patience 30, minimum improvement 0.001 |
| Seeds and fit count | Seeds 72, 172, and 272, set before construction. 8 omissions × 5 folds × 3 seeds × 2 arms = 240 fits |
| Search | Reuse frozen per-fold configuration and retained loss coefficients. No new tuning or pruning |
| Optimizer and scheduler | Adam, batch size 32 and zero weight decay. Selected learning rate, dropout, depth, width and StepLR settings within each fold |
| Hardware and checkpoints | One GPU per allocation, sequential arms, online W&B. Retain best and epoch-boundary resumable checkpoints |

The seed is shared within each matched pair, and validation uses a separate
loader generator. The CPU preflight checks identical initialized parameters
and verifies that the omission has zero gradient at the omitted output. GPU
kernels are run with the nested experiment's nondeterministic setting.

## Prepared inputs and CPU checks

Run these commands from the restored source workspace with the training
environment active.

    p="$PWD/PAGTN"
    code="$p/src/matched_loto_v1"
    root="$p/outputs/matched_loto_v1"
    py=python
    cache="$p/data/featurized/multi_task_8RI_NIST_midpolar_full"
    manifest="$root/prepared/manifest.json"

    "$py" "$code/prepare.py" \
      --nested-manifest "$p/outputs/nested_final_v1/final_manifest.json" \
      --output "$root/prepared"
    "$py" "$code/preflight.py" --manifest "$manifest" --output-root "$root" --graph-cache "$cache"
    "$py" "$code/status.py" --manifest "$manifest" --output-root "$root" --graph-cache "$cache"

The manifest records 40 shared pools, 120 pairs, 240 fit identities, partition
sizes, observed label counts and input hashes. CPU preflight rechecks the
pools, verifies all graph-cache IDs and selected sample identities, tests the
frozen model forward/backward on cached graphs, and checks W&B authentication
without creating a new tracking run.

## Training

Use the case index and seed printed by `status.py` for the smoke and canary
runs. Replace `CASE` and `SEED` below with those values.

    "$py" "$code/run_pair.py" --manifest "$manifest" --output-root "$root" \
      --graph-cache "$cache" --stage smoke --case-index CASE --seed SEED

Repeat with `--stage canary`. Once the canary passes, use
`--stage production` for the remaining cases and seeds listed in the manifest.
Exit code 75 signals a time pause. Repeat the same command to resume.
