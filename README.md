# GCRI

GCRI-MTL predicts gas chromatographic retention indices (RIs) from partially labeled molecular data. The eight endpoints combine Kováts and Van den Dool and Kratz indices with nonpolar, semi-nonpolar, midpolar, and polar stationary-phase categories.

## Source code

The [PAGTN](PAGTN/README.md) and [DeepGCN-RT](DeepGCN-RT/README.md)
directories contain the model implementations and training scripts used in
the manuscript. The [preprocessing notebooks](PAGTN/src/notebooks/01_preprocessing/)
document how the NIST and midpolar literature measurements were curated and merged.

### Original file locations

Some scripts and saved run records refer to their original locations.
The published folders group the code by purpose.

| In this repository | Original location |
| --- | --- |
| `PAGTN/src/evaluation/` folders `classical_baselines_v1/`, `fixed_structural_v2/`, `matched_loto_v1/`, `nested_review_v1/`, `nested_final_v1/`, and `source_holdout_v1/` | The same workflow folders under `PAGTN/src/` |
| `PAGTN/src/evaluation/evaluate_cv.py` | `PAGTN/src/evaluate_cv.py` |
| `PAGTN/src/external_validation/multi_task/` and `single_task/` | `PAGTN/src/multi_task/` and `PAGTN/src/single_task/`, respectively |
| `PAGTN/src/external_validation/polar_external_v1/` training and prediction scripts | `PAGTN/src/polar_external_v1/` |
| Shared `candidates.json` in the PAGTN nested tuning folder | `PAGTN/src/nested_review_v1/candidates.json` and `DeepGCN-RT/src/nested_review_v1/candidates.json` |
| `DeepGCN-RT/UPSTREAM_README.md` and `DeepGCN-RT/configs/upstream_environment.yaml` | `README.md` and `environment.yaml` under `DeepGCN-RT/src/upstream/`, respectively |

## Analysis

| Analysis | Source |
| --- | --- |
| Dataset characteristics and measurement variation | [Dataset notebook](PAGTN/src/notebooks/02_dataset_characterization/Dataset_characterization_8tasks.ipynb) and [curation checks](PAGTN/src/evaluation/dataset_diagnostics/) |
| Nested CV metrics, paired intervals, and training costs | [CV evaluation](PAGTN/src/evaluation/evaluate_cv.py) and [random-forest baselines](PAGTN/src/evaluation/classical_baselines_v1/) |
| Scaffold and Morgan-cluster splits | [Partition checks](PAGTN/src/evaluation/nested_review_v1/) and [fixed-configuration comparison](PAGTN/src/evaluation/fixed_structural_v2/) |
| Task omission and source holdouts | [Matched LOTO](PAGTN/src/evaluation/matched_loto_v1/) and [source holdouts](PAGTN/src/evaluation/source_holdout_v1/) |
| External panel preparation, scoring, and repeatability | [Preparation notebooks](PAGTN/src/notebooks/04_external_validation/) and [external validation scripts](PAGTN/src/external_validation/) |
| Endpoint-specific similarity, residuals, and interval coverage | [Prediction diagnostics](PAGTN/src/evaluation/prediction_diagnostics/) |

## Data and predictions

- The nested cross-validation records document the exact split assignments, seeds, Morgan fingerprint settings, and DeepGCN-RT SmoothL1 transition parameter. [Splits and settings](prediction_resource/nested_cv_reproducibility/)
- The prediction resource contains 365,744 model-generated RI values across 45,718 molecules and eight endpoints, with endpoint-specific diagnostics. [Prediction resource](prediction_resource/README.md)
- The provenance tables link individual retained NIST and midpolar measurements to the curated targets. [Data provenance](data_provenance/)
- The external reference-mixture records document analyte retention times, alkane brackets, and measurement exclusions. [External measurements](external_validation/External_RI_reference_mixture_measurements.csv)
