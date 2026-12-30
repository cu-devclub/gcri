# Reviewer-response nested 10-configuration protocol (V1)

## Purpose

Repeat the architecture-matched STL--MTL comparison without allowing an
outer-test molecule to influence configuration or checkpoint selection. This
is a computationally constrained nested model-selection analysis, not an
exhaustive or converged hyperparameter optimization.

## Immutable data partitions

- Dataset: `multi_task_8RI_NIST_midpolar_full.csv`.
- Outer assignment: the submitted molecule-disjoint fivefold assignment.
- Three-way manifest:
  `data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json`.
- Dataset SHA-256 recorded by the input preflight:
  `b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b`.
- Three-way-manifest SHA-256 recorded by the input preflight:
  `03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0`.
- Each outer-development partition is divided into inner training and inner
  validation. The outer-test IDs are unavailable to the tuning objective.
- STL uses endpoint-filtered manifests derived by name from the same three-way
  molecule assignments.

## Candidate search

- Exactly 10 prespecified candidates per fold, endpoint/model, and backbone.
- Candidate definitions are in `candidates.json`; their SHA-256 is recorded in
  every study and training artifact.
- The same ten common architectural/optimization candidates are used for STL
  and MTL within a backbone. MTL additionally balances the two prespecified
  task-weight schemes over five candidates each.
- All candidates are enqueued before training. Optuna is used for persistent
  execution and selection, not adaptive sampling.
- `NopPruner` is used throughout. Normal epoch-level early stopping remains
  enabled; an early-stopped trial is `COMPLETE`.
- A study is frozen only with one `COMPLETE` result for every candidate and no
  `RUNNING` or `WAITING` trials.

## Matched training factors

- Seed during candidate evaluation: 72.
- Batch size: 32.
- Weight decay: 0.
- Maximum/minimum epochs: 200/50.
- Early-stopping patience/minimum improvement: 30/0.001 RI units.
- MTL selection: unweighted macro-average inner-validation MAE.
- STL selection: endpoint inner-validation MAE.
- PAGTN retains its MSE objective and StepLR scheduler.
- DeepGCN--RT retains its SmoothL1 objective and cosine-warm-restart scheduler.
- Architecture-specific depth and width values remain backbone specific.

## Final evaluation after tuning

- Select one configuration per fold using only inner-validation performance.
- Retrain/evaluate with paired seeds 72, 172, and 272.
- Evaluate the corresponding outer fold once per seed.
- Retain molecule-level OOF predictions and report fold-, seed-, endpoint-,
  macro-, and observation-weighted summaries.
- A separate fixed-capacity STL--MTL analysis will address capacity confounding.

## Isolated namespaces

- Protocol tag: `NESTED10_V1`.
- New study names, SQLite files, output/checkpoint/log directories, and W&B
  groups are mandatory. Historical databases and outputs are read-only.

## Execution gates

1. Validate protocol comparison, candidates, hashes, endpoint counts, source
   compilation, shell syntax, imports, caches, storage, and study creation.
2. Test new-study initialization, remaining-trial, repair, and finalization
   helpers against disposable SQLite databases.
3. Run a disposable short smoke test in a separate namespace.
4. Run exactly one real candidate canary and confirm online W&B, parameters,
   epoch timing, GPU memory, best checkpoint, and resumable checkpoint.
5. Release the remaining serial tuning lanes only after the canary passes.

