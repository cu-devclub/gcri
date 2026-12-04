# GCRI-MTL nested PAGTN prediction resource v1.1

This version supplies the endpoint-specific diagnostics and reproducibility
records for the revised fivefold evaluation. It covers 365,744 PAGTN-MTL
predictions across 45,718 molecules and eight endpoints, including 308,792
compound-endpoint pairs with unmeasured RIs.

## View in the browser

- [Same-endpoint labeled-neighbor summaries](diagnostics/endpoint_labeled_proximity_summary.csv)
- [Signed and absolute residual summaries](diagnostics/endpoint_residual_summary.csv)
- [Held-out interval coverage](calibration/endpoint_conformal_evaluation.csv)
- [Exact split settings and downloadable assignments](../nested_cv_reproducibility/)

These example rows come from molecule row 1. RI values and interval endpoints
are rounded to two decimals. Interval availability is explained below.

| Endpoint | Predicted RI | Measured value available | Labeled-neighbor similarity | Nominal 90% interval (RI) |
|---|---:|---|---:|---|
| NP-K | 2431.90 | Yes | 0.150 | - |
| SNP-K | 2467.44 | No | 0.083 | 2388.49 to 2546.38 |
| MP-K | 2621.84 | No | 0.000 | - |
| P-K | 3474.27 | No | 0.150 | 3405.90 to 3542.63 |
| NP-VDK | 2406.97 | No | 0.143 | 2342.72 to 2471.21 |
| SNP-VDK | 2436.25 | No | 0.143 | 2374.63 to 2497.87 |
| MP-VDK | 2732.83 | No | 0.059 | - |
| P-VDK | 3438.09 | No | 0.120 | 3305.07 to 3571.12 |

## Predictions and diagnostics

- Download [molecules.csv.gz](molecules.csv.gz) and
  [prediction_diagnostics.csv.gz](prediction_diagnostics.csv.gz). Open the
  decompressed CSVs and join them by `row_id`.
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

## Interval calculation

Each interval uses the matching fold and endpoint. Its half-width is the
absolute calibration residual at rank ceil(0.90 * (m + 1)), where m is the
number of measured calibration labels. Eligibility requires 30 measured
labels in both halves of every outer fold for that endpoint.
