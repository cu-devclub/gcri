# GCRI-MTL nested PAGTN prediction resource v1.1

This version supplies the endpoint-specific diagnostics and reproducibility
records for the revised fivefold evaluation. It covers 365,744 PAGTN-MTL
predictions across 45,718 molecules and eight endpoints, including 308,792
compound-endpoint pairs with unmeasured RIs.

## Predictions and diagnostics

- Join `molecules.csv.gz` and `prediction_diagnostics.csv.gz` by `row_id`.
  The latter contains the predicted RI, the observed-label flag, the nearest
  training neighbor labeled at the same endpoint, its Tanimoto similarity,
  the number of labeled training candidates, and interval status and bounds.
  Similarities use the query molecule's fold-specific inner-training pool.
- `diagnostics/` contains the observed and unmeasured neighbor summaries,
  signed and absolute residual summaries, signed residual histograms, and
  residual summaries by similarity bin. Signed residuals are predicted minus
  observed RI, in RI units. Histogram intervals are left-closed and right-open.
  Observed similarity bins with fewer than 10 labels are flagged.
- `calibration/` reports held-out observed-label coverage and the per-fold,
  per-endpoint interval thresholds. Observed coverage of nominal 90% intervals
  was 89.7-94.2% across the six supported endpoints. Both midpolar endpoints
  are marked `insufficient_calibration_support`. The bounds for eligible
  unmeasured estimates use observed-label calibration. Actual coverage of
  unmeasured estimates, shifted chemical domains, and specific laboratory
  methods remains unverified.

NP, SNP, MP, and P denote nonpolar, semi-nonpolar, midpolar, and polar
stationary-phase categories. K and VDK denote Kovats and Van den Dool and
Kratz indices.

## Exact splits and settings

`exact_splits.zip` contains the original fivefold molecular assignment, the
nested inner-training/validation and outer-test memberships, the eight STL
endpoint projections, and the foldwise calibration/evaluation assignment.
The split files preserve the original zero-based row indices. The nested
split identifies the source dataset by SHA-256. The released molecule IDs
follow that dataset order.

| Setting | Value |
|---|---|
| Outer partition | Base seed 72, selected random state 1231 |
| Inner partition | Random states 72 through 76 in outer-fold order |
| Graph candidate training | Seed 72 |
| Final refits | Seeds 72, 172, and 272. The three outer-test predictions were averaged per molecule and endpoint. |
| Paired STL-MTL bootstrap | 10,000 molecule-level draws with NumPy `default_rng(72)` |
| Calibration assignment | Seed 72. Within each outer-test fold, sort by SHA-256 of seed, NUL, fold, NUL, standardized InChI, with row ID breaking ties. The first half, rounded down, calibrates the intervals. The remainder evaluates coverage. |
| Morgan fingerprints | RDKit 2025.03.5, binary, radius 2, 2,048 bits, chirality off, count simulation off, other generator settings at defaults. Similarity is Tanimoto. |
| DeepGCN-RT SmoothL1 transition | Beta = 1.0 RI unit in both STL and MTL, using unstandardized RIs and the PyTorch 2.4.0+cu121 default. |

Each interval uses the matching fold and endpoint. Its half-width is the
absolute calibration residual at rank ceil(0.90 * (m + 1)), where m is the
number of measured calibration labels. Eligibility requires 30 measured
labels in both halves of every outer fold for that endpoint.
