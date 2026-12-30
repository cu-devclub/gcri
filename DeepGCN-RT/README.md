# DeepGCN-RT

The revised GCRI-MTL manuscript uses DeepGCN-RT for the nested and fixed-configuration comparisons of single-task and multi-task learning.

| Directory | Contents |
| --- | --- |
| [`src/gcri/`](src/gcri/) | Single-task data loading and graph preparation. |
| [`src/gcri_mtl/`](src/gcri_mtl/) | Multi-task model, data loading, and graph preparation. |
| [`src/nested_review_v1/`](src/nested_review_v1/) | Fold-specific candidate training and Optuna study management. |
| [`src/upstream/`](src/upstream/) | DeepGCN-RT model, layers, and molecular graph features. |

The final nested refits and the fixed-configuration runs use the shared evaluation workflows under PAGTN. [Nested trainer](../PAGTN/src/evaluation/nested_final_v1/train_deepgcn_final.py) · [Fixed-configuration trainer](../PAGTN/src/evaluation/fixed_structural_v2/train_deepgcn_fixed.py)

Run the DeepGCN scripts from your own environment. The Bash wrapper sets the import paths and uses the Python on your path. Set `GCRI_PYTHON` if you need a different interpreter. To see the tuning options, run this from the repository root:

```sh
bash DeepGCN-RT/python.sh DeepGCN-RT/src/nested_review_v1/tune_deepgcn_nested.py --help
```

Training uses PyTorch, DGL, DGL-LifeSci, OGB 1.3.6, and Loguru 0.7.3. The shared package versions are listed in the PAGTN guide. DeepGCN-RT uses the same labeled data and molecule splits as PAGTN. Pass the cache, split JSON, and shared candidate list when running the tuner. [Shared candidate list](../PAGTN/src/evaluation/nested_review_v1/candidates.json) · [Training inputs](../README.md#retraining) · [Python wrapper](python.sh)

The upstream environment and example paths are preserved for reference. The earlier no-pruning settings in `configs/deepgcn_noprune_v2_selected_configs.json` describe the previous analysis. [Upstream documentation](UPSTREAM_README.md) · [Environment specification](configs/upstream_environment.yaml) · [License](LICENSE.md) · [Upstream revision](UPSTREAM_COMMIT)
