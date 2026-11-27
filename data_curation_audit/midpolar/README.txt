Midpolar R1C2 audit (historical paper-aligned data)

Run: python -X utf8 audit_midpolar.py
All writes are restricted to this audit directory. Source CSVs, notebooks, model targets, PDFs and jobs are unchanged.

The script reconstructs the historical filter, identity and aggregation chain: 719 physical CSV rows minus 121 blank padding rows = 598 substantive observations; 244 RI/temperature-pair exclusions leave 354; 17 unresolved structure observations leave 337. Arithmetic means yield 132 labels (78 MP-K, 54 MP-VDK) on 131 molecules. All 132 means equal both the paper-aligned midpolar targets and the combined 45,718-molecule model matrix. NIST overlap is independently checked: 119 shared molecules and 12 additions to 45,706 NIST molecules. Zero RDKit/unsupported-atom exclusions are verified from historical audits, not a fresh RDKit rerun.

retained_observation_target_provenance.csv preserves every original raw metadata field and adds audit_* columns and quality flags. Repeated exact-key values were not removed historically; 135 rows participate in repeat groups. Literature-derived entries are not independent new experiments. target_measurement_variation.csv and endpoint_variation_summary.csv describe dispersion among curated values, conditions and sources, NOT independent replicate precision or calibrated measurement error.

source_pdf_cell_checks.csv verifies 35 Ruther DB-1701 RI cells and 140 Safa B1-B4 RI cells against the local published Table 1s. Images are available for visual review. These checks establish faithful transcription against the published headers, not experimental validity of every published value. published_source_consistency_checks.csv records that all 35 Safa B2 values (labeled HP-50 at 70 C) equal the Körtvélyesi 2001 HP-50 values at 50 C, and all Safa A3/A4 pairs are identical. These patterns raise an upstream source consistency concern, not proof of a curation copying error. Upstream experimental data requires review before interpreting large K dispersion; no correction was applied.

Ruther condition metadata show rowwise increment patterns. Source Table 1 states 30 m, 0.32 mm, 0.25 um, 40 C start, 3 C/min and 260 C end. Its Table 1 footnote says a 4 min initial hold; section 2.3 says 3 min. ruther_metadata_evidence_sidecar.csv records both statements, without applying corrections or assigning a single hold. Original condition strings remain unchanged and flagged.

Strict source/column grouping must keep all sources of a molecule together. The retained midpolar graph has 3 source-molecule components and 2 column-molecule components, insufficient for a complete fivefold evaluation of both midpolar endpoints with all labels retained. Limited source/column holdouts with appropriate subset restrictions are not ruled out. These provenance diagnostics are not a substitute for predictive grouped validation.

Do not claim Concern 2 fully addressed on the basis of this audit alone: source-condition quality review and the interpretation/feasibility of grouped predictive analyses remain separate decisions. No alternative aggregation was substituted into the trained matrix.
