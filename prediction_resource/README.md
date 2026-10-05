# GCRI-MTL prediction resource

The workbook
`GCRI_MTL_8Task_RI_Predictions_v1.xlsx` is Version 1 of the public prediction
resource. It contains eight PAGTN/GCRI-MTL retention-index predictions for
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

The workbook-generation and diagnostic code is provided under
`PAGTN/src/multi_task/`, and the prediction-resource notebook is under
`PAGTN/src/notebooks/05_prediction_resource/`.
