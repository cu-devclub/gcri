# GCRI-MTL prediction resource

## Current nested-CV resource

- [Browse prediction examples and endpoint diagnostics](nested_cv_v1/).
- [View the exact split settings and download the assignments](nested_cv_reproducibility/).
- Download the full [prediction and diagnostic CSV](nested_cv_v1/prediction_diagnostics.csv.gz)
  and [molecule identifiers CSV](nested_cv_v1/molecules.csv.gz). Both files are gzip-compressed.

## Earlier prediction workbook

[Download the archived prediction workbook](GCRI_MTL_8Task_RI_Predictions_v1.xlsx)
to inspect the earlier resource. It contains eight PAGTN/GCRI-MTL retention-index predictions for
each of 45,718 molecular
identities (365,744 model-generated values). Of these, 308,792 correspond to
compound--endpoint combinations without a curated experimental measurement in
the development dataset.

## Workbook sheets

- `predictions`: InChI, compound name, SMILES, eight predicted RI values,
  prediction fold, and maximum Morgan-fingerprint Tanimoto similarity to the
  applicable fold-specific inner-training pool.
- `prediction_diagnostics`: InChI, prediction fold, and eight endpoint-specific
  `Within_InnerTrain_RI_Range` flags.
- `diagnostic_ranges`: the fold- and endpoint-specific observed-label counts
  and RI ranges used to construct the descriptive range flags.
- `README`: field definitions and interpretation notes included in the
  workbook.

Endpoint columns and values consistently use `NP-K`, `SNP-K`, `MP-K`, `P-K`,
`NP-VDK`, `SNP-VDK`, `MP-VDK`, and `P-VDK`. NP, SNP, MP, and P denote
nonpolar, semi-nonpolar, midpolar, and polar; K and VDK denote Kovats and Van
den Dool and Kratz indices.

Every molecule was excluded from gradient-based fitting of the fold model used
to generate its predictions. The similarity and range fields are descriptive
context only; they are not calibrated uncertainty estimates or formal
applicability-domain guarantees.

The workbook contains model-generated predictions rather than redistributed
source measurements. Experimental RI records from the NIST Chemistry WebBook
and cited literature remain subject to their respective source terms.

The [earlier source layout](https://github.com/cu-devclub/gcri/tree/fafb86b746b954310cce8a59cb92f40774c59dfb/PAGTN/src) preserves the code for the archived workbook. The code used to build the published diagnostic resource is available in the [archived analysis revision](https://github.com/cu-devclub/gcri/tree/184cd7a4b69cd9623d4f6f9bcd96037c61abd80d/PAGTN/src/evaluation/prediction_diagnostics).

## Structural-partition records

Two CSV files report the molecule and observed endpoint-label counts used to
assess structure-based data separation in the revised study:

- `morgan_cluster_partition_endpoint_counts.csv` contains counts for every
  inner-training, inner-validation, and outer-test Morgan-fingerprint
  chemical-cluster partition.
- `bemis_murcko_partition_endpoint_counts.csv` contains the corresponding
  counts from the strict Bemis--Murcko scaffold feasibility assessment.

The strict scaffold partitions were not used for an eight-endpoint model
comparison because MP-K had no inner-validation labels in any fold and no
outer-test labels in three folds. They are provided to document why the
Morgan-fingerprint chemical-cluster partitions were used for the structural
sensitivity analysis.
