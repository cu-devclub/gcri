# Nested cross-validation protocol v1

`exact_splits.zip` contains the original outer-fold assignments, the exact
nested inner-training, inner-validation and outer-test assignments, the eight
STL endpoint projections, and the calibration/evaluation assignments used for
Table 6. The archived split files retain the original zero-based dataset row
indices and specify the source dataset by SHA-256.

| Item | Exact setting |
|---|---|
| Outer partition | Base seed 72, selected random state 1231 |
| Inner partitions | Random states 72 through 76 in outer-fold order |
| Candidate training | Seed 72 |
| Final refits | Seeds 72, 172 and 272, with predictions averaged before scoring |
| Paired molecule bootstrap | 10,000 draws with NumPy `default_rng(72)` |
| Calibration/evaluation assignment | Seed 72. Within each outer-test fold, sort by SHA-256 of seed, NUL, fold, NUL, standardized InChI, breaking ties by row ID. The first half, rounded down, is used for calibration and the remainder for evaluation. |
| Morgan fingerprints | RDKit 2025.03.5 binary vectors, radius 2, 2,048 bits, chirality off, count simulation off, other generator settings at defaults. Similarity uses Tanimoto. |
| DeepGCN-RT SmoothL1 transition | Beta = 1.0 RI unit for STL and MTL, on unstandardized targets with PyTorch 2.4.0+cu121. |
