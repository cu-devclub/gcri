# Exploratory source-purged PAGTN holdouts V1

This package prepares twelve authorized fits: two prespecified source holdouts,
three initialization seeds (72, 172, 272), and matched PAGTN MTL/STL arms.
It never submits a job. The outer queue must wait for the existing nested
pipeline and other GPU work to finish before allocating one source-holdout GPU
at a time. No original dataset, graph cache, pinned package, manuscript, or
running job is changed.

## Scientific comparison and reference protocol

The reference is PAGTN candidate 4 from `nested_review_v1/candidates.json`:
three layers, 256 hidden and output-node features, four heads, dropout 0.2,
Adam learning rate 0.0003 and weight decay 0, StepLR step 70 and gamma 0.5,
batch size 32, maximum 200 epochs, minimum 50 epochs, patience 30 and minimum
validation improvement 0.001. Both arms use MSE. MTL uses equal coefficients
and observed-label normalization, `sum(mask * squared_error) / sum(mask)`.
MTL selects its checkpoint by the unweighted eight-endpoint validation MAE;
STL selects by its target's validation MAE. All eight validation endpoints
must have labels. Seeds are set before model construction in both arms.
Training and validation loader RNGs are separate. The existing model and
explicit epoch-boundary RNG callbacks are copied into `vendor/` and their
original paths/hashes are recorded in `VENDOR_SOURCES.json`.

There is no new hyperparameter search, sampler, pruner, selected Optuna trial,
or fivefold experiment. Candidate 4 is frozen independently of these new
holdout outcomes, but it carries historical dataset-level configuration
selection information. These results are exploratory stress tests, not an
independent nested selection result. They must not replace or be merged into
the running nested experiment.

## Source, identity and target rules

`prepare_manifest.py` first reconstructs all 56,952 observed targets on all
45,718 rows of the unchanged eight-task matrix, whose SHA-256 is
`b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b`.
It requires 146,503 retained NIST and 337 retained Midpolar observations.
The full InChI is the historical molecular identity. The historical RDKit
canonical-SMILES string supplies an additional equality constraint: two rows
with an identical string always stay together. No new salt, tautomer,
stereochemistry or constitution-only collapse is introduced.

Holdout 1 tests 42 MP-KV targets from Xu2019 on DB-624, DOI
`10.1016/j.chroma.2019.01.011`, with 36 remaining HP-50 targets before the
development split. This combines column, publication and chemical-cohort
changes. No repeated target crosses the two columns, so it cannot isolate
a column effect or establish within-molecule cross-column agreement.

Holdout 2 tests 19 MP-VAN targets from D'Agostino and Provost (1985) on
DB-1701, DOI `10.1016/0021-9673(85)80005-4`, with 35 remaining Ruther2000
DB-1701 targets before the development split. It retains the recorded column
name while changing publication and chemical cohort.

All InChI/SMILES identities of each test cohort are removed from **every
endpoint** of training and validation. The verified source alias crosswalk
also removes the held-out publication's records globally, including 61 NIST
records on three other endpoints for the 1985 study. Xu2019 has no matching
named retained NIST publication reference; that result is not evidence about
unknown references. Consequently all 595 NIST observations with unidentified
publication keys are removed symmetrically from both development sets before
reaggregation. They affect the SP-VAN endpoint. Remaining development means
are computed afresh, and molecules with no surviving supervision are excluded.
The test target is the arithmetic mean of the held-out source's retained
observations for that molecule and endpoint. Secondary reporting and unknown
original experimental ancestry remain limitations even after this purge.

The development pool is split approximately 80/20 using seed 72 and
deterministic SHA-256 ordering of identity groups. Grouped availability-only
repair ensures nonzero training and validation counts for all eight tasks;
no numerical RI value enters split selection. Exact source and partition
counts, record decisions, target changes and input/output hashes accompany
the manifest. Splits are held constant across both arms and all three seeds.

## Cache and runtime controls

Only graph structures are reused from the historical eight-task PAGTN cache.
Its manifest must match the original dataset hash, row count and internal task
order. Each loaded graph must match its original row ID, SMILES and InChI,
and have 94 node and 42 edge features. Cached targets and masks are ignored;
all targets and masks come from each source-purged `matrix.csv`.
Missing graphs, metadata mismatches, changed hashes and invalid checkpoints
stop execution. No model, CPU, cache or tracking fallback is attempted.

Every fit defaults to an online W&B run in a new Source-Holdout-V1 project and
group. Local configs, CSV logs, epoch timing/memory evidence, best checkpoints,
last checkpoints and predictions remain the authoritative artifacts. W&B
authentication must be checked during CPU preflight before GPU allocation.
The disposable smoke namespace runs one epoch and exports validation
predictions only. It never loads a test dataset or exports test predictions.

One real pair-0 canary allocation follows the disposable smoke. Both arms
must complete and pass `verify_canary.py` before the remaining five pairs are
released. The canary gate checks online tracking, epochs, best and resumable
checkpoint hashes, finite timing, GPU memory below 20 GiB and projected pair
runtime within four shared seven-hour budgets. A failed or incomplete canary
stops the outer queue for inspection; no automatic additional canary allocation
is authorized by this package.

Production pairs receive one shared 25,200-second rollover deadline in an
eight-hour allocation, including both sequential fits. A fit recomputes the
remaining deadline after cache and tracking setup. If insufficient time
remains before training, it records NOT_STARTED. Epoch-boundary rollover
returns 75 with a verified last checkpoint. Four allocations per pair/fit
(initial plus three recovery waves) are the maximum; hard failures stop.
`validate_resume.py` loads checkpoints on CPU to verify the exact manifest,
run identity, source revision, explicit RNG state, optimizer, scheduler and
optimization progress. A started fit without a valid checkpoint is invalid;
an untouched registered fit or explicit pre-training deadline exit is reported
separately as NOT_STARTED. Original minimum epochs and stopping rules persist
across resumptions. Global locks serialize both pair workers and fit workers.

## Outputs and interpretation

The 12 manifest rows are adjacent matched pairs: indexes 0/1, 2/3 and 4/5
test MP-KV with seeds 72/172/272; indexes 6/7, 8/9 and 10/11 test MP-VAN.
MTL precedes STL within each pair. Three predictions are averaged for each
molecule and arm before calculating the primary endpoint MAE and paired
MTL-minus-STL difference. Seed-specific MAEs and their sample SD describe
initialization variation. Paired 10,000-resample molecule bootstrap intervals
are conditional on those fits and do not quantify variation across sources,
new model selection or arbitrary laboratory conditions. No eight-endpoint
macro score is computed from the single-endpoint test cohorts.

## Commands

On the preparation computer, run `prepare_manifest.py --dataset ORIGINAL8CSV
--nist NIST_PROVENANCE.csv.gz --midpolar MP_PROVENANCE.csv --crosswalk
VERIFIED_ALIASES.csv --output NEW_PREPARED_DIRECTORY`. The supplied
`prepared/manifest.json` can be deployed with its relative artifacts; original
Windows input paths are provenance descriptions and are not used by training.

With the original PAGTN virtual environment on the GPU server:

```bash
python preflight.py --manifest prepared/manifest.json --featurized-dir "$CACHE" --runtime --online-check --report "$RESULTS/preflight.json"
python -m unittest test_protocol -v
python -m unittest test_rng_resume -v
bash run_smoke.sh "$PYTHON" prepared/manifest.json "$CACHE" "$RESULTS"
python run_pair.py --manifest prepared/manifest.json --pair-index 0 --featurized-dir "$CACHE" --output-root "$RESULTS" --rollover-seconds 25200 --max-allocations 4
python verify_canary.py --manifest prepared/manifest.json --output-root "$RESULTS"
python status.py --manifest prepared/manifest.json --output-root "$RESULTS" --verify-resume
python run_pair.py --manifest prepared/manifest.json --pair-index 1 --featurized-dir "$CACHE" --output-root "$RESULTS" --rollover-seconds 25200 --max-allocations 4
python aggregate.py --manifest prepared/manifest.json --output-root "$RESULTS" --destination "$RESULTS/aggregate"
```

Here CACHE is `PAGTN_ROOT/data/featurized/multi_task_8RI_NIST_midpolar_full`.
The remaining pair indexes are 2 through 5, serialized by the outer queue.
These commands describe worker invocations; all GPU invocations wait for
the existing work and the ordered preflight/smoke/canary gates.
