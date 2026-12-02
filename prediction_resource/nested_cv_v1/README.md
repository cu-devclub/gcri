# GCRI-MTL nested PAGTN prediction resource v1

This snapshot contains category-average retention-index predictions from five
molecule-disjoint outer folds. Predictions for each molecule average the
three refits (72, 172, 272) that held that molecule out of fitting and model
selection. It reports 365,744 prediction rows spanning 45,718 molecules and
eight endpoints. There are 56,952 compound-endpoint pairs with observed labels
and 308,792 estimates for unmeasured combinations.

- Join `prediction_diagnostics.csv.gz` to `molecules.csv.gz` by `row_id`.
  `observed` marks label availability. The stored RI values are model
  predictions. Source measurements are available under their respective
  source terms.
- `nearest_labeled_similarity` is the exact binary Morgan Tanimoto maximum
  over molecules in the query fold's inner-training partition with an observed
  target for `endpoint_id`. `nearest_labeled_training_row_id` links to a
  matching training molecule. `inner_train_labeled_n` gives that pool's count.
  The shared-pool values separately describe structural proximity to the entire
  inner-training pool. Similarity is a descriptive support measure.
- `diagnostics/` gives endpoint-specific proximity distributions, signed
  and absolute residual summaries, signed residual histograms, and residual
  summaries in fixed similarity bins. Signed residuals are prediction minus
  observed RI. Histogram intervals are left-closed and right-open. Bins below
  10 observed pairs are flagged in the similarity-bin summaries.
- `calibration/` contains the exact foldwise calibration/evaluation
  assignments, residual thresholds, and coverage on observed evaluation
  labels. Endpoints needed at least 30 observed labels in each half of each
  fold. `lower_90_ri` and `upper_90_ri` apply the relevant fold and endpoint
  threshold to unmeasured estimates. The interval status flags MP-K and
  MP-VDK as `insufficient_calibration_support`.
- Observed empirical coverage ranges from 89.7% to 94.2% for the six eligible
  endpoints. The nominal 90% target assumes exchangeability with the
  calibration scores. Coverage on unmeasured combinations, shifted
  chemical domains, or individual laboratory methods is unverified.

NP, SNP, MP, and P denote nonpolar, semi-nonpolar, midpolar, and polar
stationary-phase categories. K denotes Kovats and VDK denotes Van den Dool
and Kratz.

## Reproduce the analysis

`inputs/` contains the checksum receipt from the validated prediction run.
`protocol/` contains the exact graph-model splits, candidate grid,
selected configurations, training and analysis seeds, fingerprint parameters,
and the SmoothL1 transition. `SHA256SUMS` fixes the files in this snapshot.

The Python diagnostics use the archived, lossless three-seed wide prediction
input `primary_pagtn_all_endpoint_predictions.csv`, whose SHA-256 is listed
in the validated input receipt. This research input includes curated measured
values. Obtain the hash-matched research input from the study authors under
the source terms to rerun analyses using those labels. The neighbor computation
was reproduced with Python 3.9.25, NumPy 1.26.4, pandas 2.3.3, and RDKit 2025.03.5.

    python scripts/build_labeled_neighbors.py --predictions /path/to/primary_pagtn_all_endpoint_predictions.csv --splits protocol/data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json --proof inputs/REPORT_COMPLETE.json --output reproduced_neighbors --workers 5

For the interval check, place the wide input and the exact
`mtl8_outer_test_k5_seed72.json` in the same inputs directory.

    python scripts/validate_conformal.py --inputs /path/to/verified_inputs --receipt inputs/REPORT_COMPLETE.json --output reproduced_calibration

The earlier workbook in the parent directory archives the previous protocol.
