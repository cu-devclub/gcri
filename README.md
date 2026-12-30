# GCRI

GCRI is an eight-endpoint graph-learning framework for predicting gas
chromatographic retention indices from partially labeled molecular data. The
endpoints combine Kovats and Van den Dool and Kratz indices with nonpolar,
semi-nonpolar, midpolar, and polar stationary-phase categories.

## Repository scope

The [revised nested CV and matched LOTO workflows](prediction_resource/nested_cv_reproducibility/README.md) are documented with exact split assignments, candidate configurations, per-fold validation scores and selected source files.

The model directories also retain the earlier fixed-split tuning and evaluation workflows. See the [PAGTN](PAGTN/README.md) and [DeepGCN-RT](DeepGCN-RT/README.md) guides for the source layout and the scope of those earlier workflows.

## Prediction resource

The [current nested-CV prediction resource](prediction_resource/README.md)
provides 365,744 model-generated RI values across 45,718 molecules and eight
endpoints, with endpoint-specific diagnostics. The same page links to the
earlier workbook for reference.

## Endpoint order

Presentation and exported summaries use nonpolar, semi-nonpolar, midpolar,
and polar order for Kovats indices, followed by the same order for Van den
Dool and Kratz indices.
