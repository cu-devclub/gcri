# GCRI-MTL nested prediction resource

The resource contains 365,744 RI estimates for 45,718 molecules and eight
endpoints, including 308,792 unmeasured compound-endpoint pairs.

- [Molecule identifiers](molecules.csv.gz) gives the InChI and SMILES for each
  molecule row ID.
- [Predictions and diagnostics](prediction_diagnostics.csv.gz) gives the RI
  estimates, observed-label flags, labeled-neighbor similarity scores, and
  nominal 90% interval bounds where supported.

Decompress both files and join them by `row_id`. Neighbor IDs identify rows in
`molecules.csv.gz`. Table 6 of the manuscript summarizes similarity, observed
residuals, and held-out interval coverage by endpoint. The two midpolar
endpoints are flagged as having insufficient calibration support.

The [nested CV splits and settings page](../nested_cv_reproducibility/) provides
exact split assignments, seeds, Morgan fingerprint settings, and the DeepGCN-RT
SmoothL1 transition parameter.
