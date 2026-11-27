# Data provenance and curation audit

The audit links **146,840 retained reported RI observations** to **56,952 historical molecule-endpoint means** across 45,718 molecular identities. Reconstructed means match the unchanged training targets within 1e-9 RI units.

- `nist/`: record-selection decisions, retained measurement-to-target provenance, operational classification/filtering rules, target variation, metadata coverage and grouping diagnostics.
- `midpolar/`: retained observations with source DOI, original conditions, identity links and quality flags; source-cell checks and held-out-publication crosswalk.
- `target_sensitivity/`: source/phase-deletion reaggregation, coverage and target shifts. These are target-construction diagnostics, not source-disjoint prediction results.
- `audit_target_sensitivity.py`: standard-library reconstruction of the deletion diagnostics from the retained NIST and midpolar observation files.

Large CSV exports are gzip-compressed; decompress them to recover the original export filenames before using the original hash/read-back helpers. Re-running the script writes uncompressed output CSVs. Original large extraction inputs and source papers are identified by provenance/hash but are not bundled.

## Compiled-observation dispersion

SD uses denominator n-1 and is summarized only for targets with multiple observations. Singleton SD remains undefined, not zero. Values below are in RI units.

| Endpoint | Targets | Observations | Repeated targets | Median sample SD |
|---|---:|---:|---:|---:|
| NP-K | 11,049 | 40,361 | 5,395 | 7.62 |
| SNP-K | 406 | 913 | 187 | 7.17 |
| MP-K | 78 | 281 | 35 | 47.66 |
| P-K | 3,569 | 12,216 | 2,333 | 13.03 |
| NP-VDK | 6,294 | 21,694 | 2,679 | 7.37 |
| SNP-VDK | 32,068 | 51,244 | 2,258 | 7.07 |
| MP-VDK | 54 | 56 | 2 | 2.83 |
| P-VDK | 3,434 | 20,075 | 1,700 | 12.02 |

These observations include different conditions and reused literature values; counts and SD are not independent laboratory replicate precision. Missing or inconsistent metadata remain flagged. A compound HTML page is not a publication. NIST reference/phase names remain recorded strings with unresolved aliases.

The 35 Ruther and 140 Safa numeric cells checked against the source tables match their transcription. Separate evidence records unsupported condition-field increments, the Ruther 3-versus-4-minute source discrepancy, and published-source consistency qualifications. No historical numeric targets were silently corrected.

## Predictive source checks

Two separate exploratory PAGTN-STL/MTL holdouts are prepared: 42 midpolar K molecules from Xu2019/DB-624 and 19 midpolar VDK targets from the 1985 DB-1701 cohort. Three shared seeds give 12 real fits. Test identities are excluded across all tasks and verified held-source records are purged globally before fresh means are formed. **Predictive results are pending**; they are not part of the completed data audit.

The detailed scripts and manifests document the original inputs and their hashes. `EXPORT_MANIFEST.json` hashes the repository exports; `source_export_sha256` identifies each original audit export before optional gzip compression. No training inputs or running model jobs were changed by this audit.
