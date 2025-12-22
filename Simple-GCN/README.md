# Simple-GCN

**Simple-GCN** is a graph convolutional network (GCN) baseline for predicting
gas chromatography (GC) retention indices (RI).
It is included in this repository as a comparison model alongside **PAGTN**.

The purpose of Simple-GCN is to provide a transparent and well-controlled
baseline for evaluating the benefits of attention-based architectures used in PAGTN.

---

## Overview

- Task: Retention Index (RI) prediction
- Input: Molecular graphs
- Output: Single-task or multi-task RI predictions
- Model type: Graph Convolutional Network (GCN)
- Framework: PyTorch + PyTorch Lightning

Simple-GCN follows the same data assumptions and evaluation protocol as PAGTN,
ensuring fair and direct comparison.

To run the main scripts, please use main_kfold.py and main_kfold_single.py as they were extended for running cross-folds validations.
---
