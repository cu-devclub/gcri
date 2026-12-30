# Matched PAGTN leave-one-task-out sensitivity analysis

This experiment addresses Reviewer 1 Concern 4 and Reviewer 3 Concern 2. It
reuses the dataset, primary molecular folds, graph cache, and five selected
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
endpoints and exclude the eighth from the reported task-pair effects. Training
pools can differ between omissions, so interpret each row of Figure 4 against
its own matched full reference.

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

Run on the existing server with the PAGTN environment. These commands do not
allocate a GPU.

    p=/data/project/naruemon/nang/gcri/PAGTN
    code="$p/src/matched_loto_v1"
    root="$p/outputs/matched_loto_v1"
    py="$p/venv/bin/python"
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

## GPU pilot and release

Use the initial case and seed recorded in the CPU receipt. The assigned case
has the largest shared training pool. Schedule separately from existing GPU
work so a new allocation does not interrupt current studies.

    "$py" -c 'import json,sys; x=json.load(open(sys.argv[1])); print(x["pilot_case_index"],x["pilot_seed"])' \
      "$root/CPU_PREFLIGHT_PASS.json"

For the selected CASE and SEED, use the wrapper below for one disposable smoke
pair. The smoke fits train one epoch per arm and evaluate only validation.
After both pass, run exactly one real paired canary with the same CASE and
SEED by using stage canary and passing --max-attempts 1. A successful canary
is part of the 240 fits.

    sbatch --chdir="$code" --output="$root/slurm-%j.out" "$code/run_gpu.sh" \
      "$py" --manifest "$manifest" --output-root "$root" --graph-cache "$cache" \
      --stage smoke --case-index CASE --seed SEED

The runner checks split identity, online tracking, the identical initialized
parameters within the pair, complete prediction files, epoch timing, allocated
GPU memory and both checkpoints before recording a pilot pass. Confirm the
pilot epoch timings are plausible for the other fold configurations. Then use
stage production for remaining pairs, one allocation at a time. Exit 75
indicates time rollover. Repeating the same pair command resumes the pending
arm and skips a completed arm after validating its artifacts. Each pair has a
bounded allocation budget and its own journal. The wrapper never submits
another job. No production work is admitted before both pilot checks pass.

## Reporting

    "$py" "$code/aggregate.py" --manifest "$manifest" --output-root "$root"

The report requires all 240 completed runs and checks exact observed held-out
molecule–endpoint identities against the source data. It averages predictions
over the three seeds before scoring and reports the 56 ordered task-pair
differences, omission MAE minus matched-full MAE. It also reports the three
seed-specific effects and ranges, with pooled paired molecule-bootstrap 95%
intervals using 10,000 resamples. The intervals are unadjusted and descriptive,
conditional on the fitted seed-averaged models. The three seed-specific
effects describe refitting variation under the frozen configuration. Figure
and manuscript updates use the validated numerical report.
