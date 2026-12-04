# Nested CV splits and settings

The [exact splits and settings workbook](nested_cv_splits_and_settings.xlsx)
contains every molecule assignment, the endpoint-specific STL mappings, and
the calibration and evaluation assignments. Download it to filter or look up
an individual molecule. Row IDs are zero-based and the Settings sheet lists
the source dataset hashes.

## Settings

| Item | Value |
|---|---|
| Outer partition | Five folds. Base seed 72 and selected random state 1231. |
| Inner partitions | Random states 72 through 76 in outer-fold order. Inner validation used 20% of outer development. |
| Graph candidate training | Seed 72. |
| Final graph refits | Seeds 72, 172 and 272. Predictions were averaged before scoring. |
| Paired molecule bootstrap | 10,000 draws with NumPy `default_rng(72)`. |
| Calibration and evaluation split | Seed 72. Within each outer-test fold, order by SHA-256 of seed, NUL, fold, NUL, standardized InChI, breaking ties by row ID. The first half, rounded down, is the calibration subset. |
| Morgan fingerprints | RDKit 2025.03.5, binary, radius 2, 2,048 bits, chirality off, count simulation off, remaining generator settings at their defaults. Similarity is Tanimoto. |
| DeepGCN-RT SmoothL1 transition | Beta = 1.0 RI unit in STL and MTL on unstandardized targets, using PyTorch 2.4.0+cu121. |

## Counts by fold

The calibration and evaluation columns count molecules within the outer-test
partition. Table 6 counts observed labels at each endpoint.

| Fold | Inner train | Inner validation | Outer test | Calibration | Evaluation |
|---:|---:|---:|---:|---:|---:|
| 0 | 29,259 | 7,315 | 9,144 | 4,572 | 4,572 |
| 1 | 29,259 | 7,315 | 9,144 | 4,572 | 4,572 |
| 2 | 29,259 | 7,315 | 9,144 | 4,572 | 4,572 |
| 3 | 29,260 | 7,315 | 9,143 | 4,571 | 4,572 |
| 4 | 29,260 | 7,315 | 9,143 | 4,571 | 4,572 |

## Example molecule assignments

| Molecule row ID | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---:|---|---|---|---|---|
| 0 | Inner validation | Inner train | Outer test | Inner train | Inner validation |
| 1 | Inner train | Inner train | Inner train | Inner train | Outer test |
| 2 | Inner validation | Inner train | Inner validation | Inner train | Outer test |
