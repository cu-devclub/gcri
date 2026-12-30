# Retraining the GCRI models

The release groups the Python source by its role in the manuscript. The
[source layout](source_layout.json) records the original working paths and
SHA-256 checksums. The experiment settings are stored beside their evaluation scripts. The two backbones share one candidate list. [Workflow support](workflow_support/) contains preflight,
launch, and run-validation helpers that the layout tool restores to their
original package paths. Cluster launchers, work logs, databases, checkpoints,
materialized datasets, and graph caches are kept with the server runs.

Run the following from the repository root with Python 3.10 or later. Source verification uses only the Python standard library.

```sh
python reproduction/prepare_source_tree.py
python reproduction/prepare_source_tree.py ../gcri-run
```

The first command verifies the released code and configuration checksums,
the 90 configuration selections and the five matched LOTO settings. The
second also creates a new source workspace with the original package and
import layout. It copies the sources and configuration records only.

## Training entry points

| Workflow | Training entry points and principal inputs |
| --- | --- |
| Nested CV | `PAGTN/src/nested_review_v1/tune_pagtn_nested.py` and `DeepGCN-RT/src/nested_review_v1/tune_deepgcn_nested.py` read the primary split and the ten candidate configurations. `study_inventory.py` freezes the selected runs. `PAGTN/src/nested_final_v1/prepare_manifest.py` and the backbone trainers build and run the three-seed refits. |
| Fixed structural comparison | `PAGTN/src/fixed_structural_v2/build_endpoint_splits.py` and `build_run_manifest.py` prepare assignments. The two trainers use the fixed configuration. |
| Forest baselines | `PAGTN/src/classical_baselines_v1/prepare_features.py` and `baseline_pipeline.py` prepare features, fit the forest candidates and aggregate outer-test metrics. |
| Matched LOTO | `PAGTN/src/matched_loto_v1/prepare.py` uses the full PAGTN-MTL selections for each fold. `train_one.py` fits each matched arm. |
| Source holdouts | `PAGTN/src/source_holdout_v1/prepare_manifest.py` requires the development matrix, the retained source records and the verified publication alias crosswalk. `train_source_holdout.py` fits the resulting holdouts. |
| External panels | The 90/10 PAGTN trainers, `final_train_90_10.py` and `final_train_stl_90_10.py`, use screened development data and frozen configurations. `PAGTN/src/polar_external_v1/prepare_development.py` prepares the polar split, and `train_frozen.py` trains the models. |

## Training inputs

The split workbook records molecule assignments and settings. For training, use the exact labeled CSVs and split JSONs in the [training inputs v1 bundle](../training_inputs/gcri_training_inputs_v1.zip). After restoring the source layout, extract the archive into the same workspace.

```sh
python reproduction/prepare_source_tree.py ../gcri-run
python -m zipfile -e training_inputs/gcri_training_inputs_v1.zip ../gcri-run
```

The archive includes the development matrix, eight endpoint CSVs, and the original split files. It places the Morgan split at `PAGTN/outputs/chemical_cluster_v1/morgan_r2_2048_sim060_seed72/chemical_cluster_nested_k5_seed72.json`. The audit file `TRAINING_INPUTS_SHA256.txt` lists the expected hashes of the inputs. [Split assignments and settings](../prediction_resource/nested_cv_reproducibility/README.md)

| Workflow | Inputs |
| --- | --- |
| Main nested comparison | `multi_task_8RI_NIST_midpolar_full.csv`, the eight endpoint training CSVs, and `mtl8_outer_test_k5_seed72.json` plus its endpoint-specific split JSONs. |
| Fixed structural comparison | The same labeled data and primary split, plus `chemical_cluster_nested_k5_seed72.json`. The endpoint split builder derives the fixed-comparison STL splits. |
| Random-forest baselines | The combined labeled CSV and primary split JSON. |

Before training, rebuild the graph caches with the model-specific graph preparation scripts or supply caches with their manifests. The DeepGCN-RT cache builders also read `optuna_8task_full_80_20_seed72.json`, `mtl8_full_k5_seed72.json`, and `single_tasks_8task_kfold/{task}_k5_seed72.json` for cache bookkeeping. The nested trainers use the three-way split files listed above.

The graph training environment used Python 3.9.7, PyTorch 2.4.0, DGL 2.4.0 with CUDA 12.1, DGL-LifeSci 0.3.2, Lightning 2.5.0.post0, and Optuna 4.6.0. DeepGCN-RT also used OGB 1.3.6 and Loguru 0.7.3. Use a local environment with the matching packages for training.

For fresh fits, create new run manifests with local paths. For the main nested comparison, run candidate selection before creating the final-fit manifest. The input bundle covers the main nested and fixed comparisons and the forest baselines. Source holdouts additionally require source records and the verified publication crosswalk. The external-panel trainers require the panel-specific screened data, splits, and frozen configurations.
