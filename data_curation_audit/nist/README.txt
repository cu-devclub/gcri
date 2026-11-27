NIST provenance/filter/variation audit (CPU-only, read-only historical inputs)

Reproduce in PowerShell:
& "C:\Users\nang\anaconda3\envs\DL\python.exe" "C:\Users\nang\PredictRI\tmp\reviewer1_comment2_20261127\full_audit\nist\audit_nist.py"

Start with nist_audit_summary.json, sequential_filter_ledger.csv,
six_endpoint_heterogeneity_summary.csv, and operational_classification_rules.csv.
input_hash_manifest.json binds the input CSVs, notebook, historical helper/report,
trained reference and audit script to SHA-256 values and software versions.
output_hash_manifest.json checks the exported deliverables.

retained_measurement_to_target_provenance.csv.gz contains every retained measurement.
measurement_id is the repaired checkpoint's one-based CSV record ordinal with a
stable prefix; it is not a physical text line number because CSV fields may span lines.
target_id joins to retained_target_variation_and_coverage.csv.gz. inchi is the
historical cleaned identity; raw_inchi retains the extracted value. Internal SP
names are preserved in endpoint; endpoint_display maps SP to SNP by name.
Reference/publication_key denotes the recorded citation label. source_file/
compound_page_key denotes the NIST compound page and is NOT a publication ID.
Active phase/active_phase_key preserves and normalizes the phase vendor string.
The normalization is NFKC, whitespace collapse and casefold, with missing values
kept unknown rather than merged into one artificial shared source.

Target means use all retained rows without deduplication or source weighting.
Sample SD uses ddof=1 and is missing for singleton targets. Dispersion mixes
experimental settings, publications, physical phases and possible reporting
variation; it does not identify a causal contribution or instrument repeatability.

strict_*_molecule_component_assignment.csv.gz assigns whole molecules and all
their endpoints to components, also tying identical canonical SMILES. Every
recorded source/phase label's ALL molecule members are united. Whole-component
splits therefore preserve recorded source and identity constraints. Missing or
aliased metadata still prevents proof of true bibliographic/chemical disjointness.
*_components.csv gives molecule/target/record totals and endpoint coverage.
*_group_holdout_closures.csv gives the required complete component for a named
source/phase holdout under those constraints; the closure may include other groups.
Large components constrain balanced splits. They DO NOT prove all targeted
holdouts impossible, and no predictive holdout performance is estimated here.

molecule_filter_decisions.csv.gz and all_extracted_measurement_selection_decisions.csv.gz
explain rejected as well as retained entries. metadata_quality_coverage.csv records
field presence, not completeness of physical conditions. notebook_operational_evidence.json
records relevant notebook cells without executing the notebook or reparsing HTML.
export_integrity_checks.json records read-back validation of target joins, counts,
means, sample SD, min/max, source/phase closures and component totals.

All original input hashes were checked again after the audit and were unchanged.
Only audit exports beside audit_nist.py are written; no training/jobs/network are used.
