# Classical molecular baselines for Reviewer 1 Comment 3

Protocol tag: `GCRI_CLASSICAL_RF30_V1`. These new CPU experiments evaluate
conventional predictors alongside the independently selected graph models.
They are separate from the already completed fixed-encoder structural
sensitivity analysis. No conventional-baseline result may be described as
completed until the final OOF coverage and aggregation gates pass.

## Immutable inputs

- Combined CSV SHA-256:
  `b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b`.
- Primary nested split SHA-256:
  `03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0`.
- 45,718 unique molecular identities and 56,952 observed endpoint labels.
- Endpoint availability is stored in columns named `NP-KV`, `SP-KV`, etc.;
  RI values are in the corresponding `{task}_value` columns. A mask is never
  treated as a regression target. Missing RI values are never imputed.
- Each endpoint inherits the same combined-dataset inner-training,
  inner-validation and outer-test molecular row IDs as the graph comparison.
  Observed targets are converted to float32 to match graph tensors.

The pipeline checks unique InChI identities, nonoverlapping partitions,
complete one-time outer-test molecular coverage, positive endpoint counts
and agreement with each partition's immutable label-count dictionary.

## Molecular representations

1. Binary Morgan fingerprints: radius 2, 2,048 bits, chirality disabled,
   count simulation disabled.
2. RDKit 2D descriptors: the ordered `rdkit.Chem.Descriptors._descList` from
   the recorded RDKit version. The exact names and version are frozen in
   `features_definition.json`. No conformer generation or 3D descriptors.

Features are deterministic functions of individual standardized SMILES and
may be cached once across all molecular rows. Descriptor calculation errors,
nonfinite values and float32 overflow are recorded as missing feature values.
Molecules are never silently dropped. Median imputation is fitted separately
using each endpoint/fold's inner-training feature rows. The frozen transform
is applied to validation and test rows. All-empty inner-training descriptor
columns are retained as zeros. No global feature selection is performed.

## Predictor and candidate selection

Each representation has one endpoint-specific `RandomForestRegressor` for
each of eight endpoints and five outer folds: 80 studies total.

Both representations use the same 30 prespecified, unique combinations:

| Factor | Values |
|---|---|
| Number of trees | 256, 512 |
| Maximum depth | Unrestricted, 16, 32 |
| Minimum samples per leaf | 1, 2, 4 |
| Maximum features per split | Square root, 0.1, 0.3 |
| Bootstrap sampling | Enabled |
| Tree criterion | Squared error |
| Candidate seed | 72 |

Candidate 0 is 512 trees, unrestricted depth, minimum leaf size 1 and square
root feature sampling. The other 29 candidates are selected without
replacement from the remaining grid combinations using Python random seed
72 before any training. Candidate IDs and full settings are persisted in
`protocol.json`; this is a prespecified finite search, without adaptive
sampling or pruning.

Model selection uses endpoint MAE over inner-validation observations only.
Ties select the smallest candidate ID. Random forests have no gradient
optimizer or epoch-based early stopping: each candidate grows to its fixed
tree count. Forests are grown in chunks of 64 trees solely for checkpointing;
validation results do not stop or extend a candidate.

Each new study requires 30 COMPLETE distinct candidates and no RUNNING,
WAITING or failed candidate before freezing. The complete tuning workload
is 2 representations x 8 endpoints x 5 folds x 30 candidates = 2,400 fits.

## Final refits and evaluation

After all 80 studies pass the freeze gate, final models are fitted from fresh
initialization with seeds 72, 172 and 272, using the SAME inner-training rows
as candidate evaluation. Inner-validation rows are not added to training.
The selected tree count and hyperparameters are fixed. There are 240 final
fits. Outer-test predictions are generated only after verified freezing.

Average the three predictions for each compound-endpoint pair before
calculating metrics. Endpoint MAEs are mean plus or minus sample SD across
five folds. Eight-endpoint and six-endpoint macro-MAE first average endpoint
MAEs within each fold; the six-endpoint summary excludes MP-K and MP-VDK.
Pooled micro-MAE combines all observed OOF errors. Every representation must
cover all 56,952 observed labels exactly once after seed averaging.

Raw computational outputs preserve internal task IDs. Publication display
must map SP-KV/SP-VAN to SNP-K/SNP-VDK and use NP, SNP, MP, P order within
K and VDK systems. `protocol.DISPLAY` gives the explicit name mapping.

## Tracking, recovery and storage

Every real fit requires a successful online W&B initialization; offline
fallback is disabled. W&B run ID, URL and online mode are recorded in metrics.
All settings, source hashes, feature hashes, split hashes, attempts,
validation predictions and metrics are retained locally.

A serial file lock permits one active fitting lane per output namespace.
SQLite stores WAITING/RUNNING/COMPLETE/FAIL status and preserves attempt
history. An interrupted forest resumes from its last completed 64-tree
checkpoint. Failed fits require deliberate `reset-failed` after repair.
Completed tuning forests are discarded after their metrics and predictions
are saved, because selected configurations will receive fresh final fits.
All 240 selected final models are retained in compressed form.

Wall-clock fitting records include preprocessing, forest construction,
validation/test prediction and checkpoint serialization, with checkpointed
elapsed time accumulated across worker restarts. They exclude W&B startup
before the fitting timer. These CPU records must not be labelled GPU costs.
Tree counts and completed fits describe optimization effort for forests;
gradient optimizer updates are not applicable.

Preparation and feature generation pin `protocol.py` and
`prepare_features.py`. The first fitting worker also pins the training
source and software manifest. Scientific changes require a new namespace.

## Comparison with the pending graph experiment

| Factor | Graph comparison | Classical baselines |
|---|---|---|
| Dataset and primary molecular partitions | Frozen combined CSV and nested split | Identical hashes and observed endpoint subsets |
| Model selection data | Inner validation only | Inner validation only |
| Selection metric | Endpoint MAE for STL | Endpoint MAE |
| Final training rows | Inner training only | Identical inner-training endpoint rows |
| Final seeds | 72, 172, 272 | Identical |
| Final seed aggregation | Average predictions before metrics | Identical |
| Tuning budget | Previously authorized 10 candidates | Prospective 30-candidate default for new studies |
| Training objective | MSE or SmoothL1 | Squared-error trees |
| Stopping | Epoch limits and validation early stopping | Prespecified forest size; no early stopping |
| Hardware | Recorded GPU allocation | CPU workers; actual thread count per fit |

The different tuning budget, objective and model-specific stopping procedure
are deliberate and must be reported. The baseline experiment is a predictive
comparison; it does not isolate shared supervision in the way intended by
the separate fixed-configuration STL/MTL experiment.

## Command line

```text
python prepare_features.py prepare --dataset CSV --splits JSON --output OUT --skip-features
python prepare_features.py features --output OUT
python baseline_pipeline.py status --output OUT
python test_pipeline.py
python baseline_pipeline.py run --output OUT --threads 8 --stage tuning --representation morgan --task SP-VAN --fold 0 --candidate-id 12 --max-fits 1
python baseline_pipeline.py run --output OUT --threads 8 --stage all --time-budget-seconds 136800
```

`--stage all` finishes tuning, verifies and freezes all 80 selections, creates
the final-fit queue, runs final fits and aggregates complete OOF predictions.
A wall-time checkpoint exits successfully with remaining fits WAITING;
the next serial worker resumes. A genuine fit failure exits nonzero with a
FAIL row. `status`, `freeze`, `aggregate` and `reset-failed` are also available
as explicit subcommands. Never use `reset-failed` as a substitute for finding
and correcting a real failure.

Run representative largest-endpoint CPU canaries for both representations,
including checkpoint I/O, before releasing the complete workload. Confirm
online W&B, CPU memory, runtime and valid validation predictions. Existing
graph tuning continues in its own namespace and is not modified by this work.
