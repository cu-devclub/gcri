# Selected final fits for NESTED10_V1

This is the previously planned final-evaluation stage of the authorized
10-candidate nested comparison. It performs no new hyperparameter tuning.
The prospective 30-candidate default does not alter the existing study.

Only the completed global `finalized_inventory.json`, accompanied by
`ALL_TUNING_FROZEN`, can initialize this stage. All 90 model/fold studies must
contain exactly one COMPLETE evaluation for each candidate 0–9, no waiting,
running or pruned candidates, and the recorded validation-selected parameters.
Historical failed attempts are retained and do not replace a completed
candidate. The current inventory has 900 successful evaluations, possibly
more trial-attempt records.

## Immutable comparison

- Dataset: 45,718 compounds, 56,952 observed labels; SHA-256
  `b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b`.
- Combined three-way assignments SHA-256
  `03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0`.
- Endpoint STL CSVs and manifests are the original endpoint-filtered primary
  assignments, not newly generated splits.
- Final training retains inner-training rows. Inner-validation data select the
  checkpoint. Validation rows are not added to the fitting pool.
- Selected depth, width, dropout, learning rate, scheduler and MTL task-weight
  scheme are copied by candidate identity from each frozen study.
- Adam, batch size 32, weight decay 0, maximum/minimum 200/50 epochs,
  patience 30 and improvement threshold 0.001 remain unchanged.
- PAGTN uses its existing masked MSE; DeepGCN uses existing masked SmoothL1
  (default transition parameter 1.0). Equal/balanced coefficients retain their
  existing internal tensor order and numerical values.

## Fresh initialization and recovery

There are 270 final fits: two backbones × nine models × five folds × seeds
72, 172 and 272. Every seed starts from fresh weights; tuning checkpoints are
never used as final initialization. All artifacts use `nested_final_v1` and
W&B project `GCRI-Nested10-Final-V1`.

PAGTN is seeded before model construction. It uses an explicit train-loader
generator. RNG state is saved in both best and last checkpoints, including
Python, NumPy, Torch, CUDA and sampler-generator state. Restoration also
rewinds Lightning's startup-only extra iterator draw at `on_train_start`.
The validation loader has a separate generator (`seed + 1000003`) so creating
new validation workers during recovery cannot perturb the model/dropout RNG.
Sanity-only validation steps are disabled. These are recovery/engineering
settings; partition membership, epoch-validation criterion and loss are
unchanged. The complete helper source is hashed before finalization.

DeepGCN preserves its existing epoch-boundary model, optimizer, scheduler,
all RNG streams, train-generator, history, best score and optimizer-update
counter. A resumed fit continues the same run identity and selected config.

The per-fit 7-hour wall-time guard pauses with exit code 75 before an 8-hour
allocation ends. A rollover can occur before the minimum training epoch; it
is not completion. Actual final metrics require at least 50 completed epochs
and either the configured early-stopping rule or the 200-epoch limit.
Temporary best/last files and success JSONs use atomic writes where supported.

CPU tests verify bitwise continuous-versus-resumed tiny-model training,
including persistent workers and a time pause before minimum epochs. This
checks RNG/loop recovery; bitwise GPU kernel determinism is not claimed.

## Artifacts and evaluation

`final_manifest.json` contains 90 selected config identities and 270 run
entries. Each artifact directory contains `config.json`, `metrics.json`,
`resume_identity.json`, observed-label `outer_test_predictions.csv`, and
references/hashes for best and resumable checkpoints. CSV `row_id` is always
the combined-source row ID; `source_row_id` preserves the native endpoint CSV
row ID. Each row also carries InChI, backbone, mode, endpoint, fold, seed,
truth and prediction.

MTL fits additionally retain `outer_test_all_outputs.csv` for every outer-test
molecule × all eight endpoints. Unobserved truths are missing and are flagged
by `observed=0`/`mask=0`. These outputs refresh the RI prediction resource;
they are not additional experimentally observed labels or MAE observations.

The CPU reporting stage averages the three predictions for each observed
compound–endpoint pair before computing endpoint fold mean/sample SD,
eight/six-endpoint macro-MAE and pooled micro-MAE. Five folds remain the fold
replicates. Paired molecule-level bootstrap intervals are conditional on the
fitted models. Seed-specific values are diagnostics, not 15 independent folds.

Recorded runtime and allocated-memory peaks describe the final process.
Epoch and optimizer-update counters continue across resumed allocations.
W&B must initialize online before fitting; IDs/URLs and mode are retained.

## Gated queue

Parent orchestration owns Slurm submissions. Required sequence:

1. Existing global tuning finalizer completes successfully.
2. `prepare_manifest.py`, `preflight.py`, both CPU test programs and environment
   import/authentication checks pass.
3. One disposable GPU smoke allocation runs both selected backbone models for
   one epoch in `BASE/smoke`; inference is validation-only, output status is
   `SMOKE_COMPLETE`, and no outer-test scores are generated.
4. Exactly one real canary allocation runs a selected PAGTN/DeepGCN pair to
   full completion, checking online logging, full epochs, memory/timing and
   best/last checkpoints.
5. Only a verified canary releases the serial production array. Previously
   completed canary fits are skipped by checksummed completion, not existence.
   Invalid completions fail; they are not silently overwritten.
6. Missing timeout/preemption fits may resume with the same config/source
   hashes. Hard training failures stop release until inspected.
7. CPU validation, aggregation, bootstrap, figures, tables and resource exports
   run only when all 270 completion artifacts pass validation.

GPU concurrency remains the already verified two-backbone paired allocation:
one allocation at a time, one visible GPU per model. This package submits no
Slurm jobs on its own.
