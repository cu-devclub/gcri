# GCRI

GCRI-MTL predicts gas chromatographic retention indices (RIs) from partially labeled molecular data. The eight endpoints combine Kováts and Van den Dool and Kratz indices with nonpolar, semi-nonpolar, midpolar, and polar stationary-phase categories.

## Manuscript code and reproduction

The revised manuscript compares single-task and multi-task learning for PAGTN and DeepGCN-RT using fivefold nested, molecule-disjoint cross-validation. The model guides identify the source for training and evaluation. [PAGTN](PAGTN/README.md) · [DeepGCN-RT](DeepGCN-RT/README.md)

Anyone can check the release locally with Python 3.10 or later. From the repository root, run:

```sh
python reproduction/prepare_source_tree.py
```

The release includes the training code and experiment settings. The training-input bundle provides the labeled datasets and split JSONs for fresh nested and fixed-comparison runs. The split workbook also documents the assignments for inspection. [Training inputs v1](training_inputs/gcri_training_inputs_v1.zip) [Reproduction guide](reproduction/README.md) · [Nested CV records](prediction_resource/nested_cv_reproducibility/README.md)

## Data and predictions

- The prediction resource contains 365,744 model-generated RI values across 45,718 molecules and eight endpoints, with endpoint-specific diagnostics. [Prediction resource](prediction_resource/README.md)
- The provenance tables link individual retained NIST and midpolar measurements to the curated targets. [Data provenance](data_provenance/)
- The external reference-mixture records document analyte retention times, alkane brackets, and measurement exclusions. [External measurements](external_validation/External_RI_reference_mixture_measurements.csv)
