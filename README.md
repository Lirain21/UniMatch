# UniMatch

Official implementation of ICLR 2025 paper:

**"UniMatch: Universal Matching from Atom to Task for Few-Shot Drug Discovery"**

## Overview

UniMatch is a few-shot molecular property prediction framework that performs universal matching from atom-level representations to task-level relations. It leverages a context-aware relation network with meta-learning (MAML) to achieve strong generalization across diverse molecular property prediction tasks with limited labeled data.

## Project Structure

```
UniMatch_Code/
├── main.py                  # Training entry point
├── parser.py                # Argument parser & configuration
├── script_train.sh          # Training launch script
├── chem_lib/
│   ├── datasets/            # Dataset loading & meta-task sampling
│   │   ├── loader.py        # Data loading utilities
│   │   ├── samples.py       # Few-shot episode sampling
│   │   └── batch.py         # Batch construction
│   ├── models/
│   │   ├── encoder.py       # GNN molecular encoder (GIN/GCN/GAT/GraphSAGE)
│   │   ├── relation.py      # Context-aware relation network & matching module
│   │   ├── mol_model.py     # ContextAwareRelationNet model
│   │   ├── maml.py          # Modified MAML with ANIL support
│   │   └── trainer.py       # Meta-training & evaluation logic
│   ├── model_gin/           # Pretrained GNN weights
│   └── utils.py             # Utility functions
└── data/
    ├── tox21/               # Tox21 dataset
    ├── sider/               # SIDER dataset
    ├── muv/                 # MUV dataset
    └── toxcast/             # ToxCast dataset
```

## Requirements

- Python 3.10
- CUDA 12.1

## Installation

```bash
# Create conda environment
conda create -n unimatch python=3.10
conda activate unimatch

# Install PyTorch
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu121

# Install RDKit
pip install rdkit

# Install PyTorch Geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.4.0+cu121.html

# Install other dependencies
pip install pandas
pip install joblib
pip install torchmetrics
pip install learn2learn
```

## Datasets

We use four benchmark datasets for few-shot molecular property prediction:

| Dataset  | # Tasks | Description |
|----------|---------|-------------|
| Tox21    | 12      | Toxicity prediction |
| SIDER    | 27      | Side effect prediction |
| MUV      | 17      | Maximum unbiased validation |
| ToxCast  | 617     | Toxicity screening |

Place the datasets under the `data/` directory. Each dataset folder should contain a `raw/` subfolder with the corresponding CSV file.

## Matching Tricks

The enhanced matching attention module supports two optional tricks:

| Trick | Argument | Default | Description |
|-------|----------|---------|-------------|
| **Trick 1**: Label-Aware Value Modulation | `--use_label_modulation` | 1 (ON) | Modulate value by label: `V = s_emb * (1 + label_emb)` |
| **Trick 2**: L2 Normalize Q/K | `--use_l2_normalize_qk` | 1 (ON) | L2 normalize query and key before computing attention scores |

When both tricks are OFF, the module degenerates to plain Q-K attention with `V = s_emb` and fixed temperature `1/sqrt(d)`.

## Training

> **Note**: For each experiment (dataset), the optimal `--meta-lr` should be searched within the range of **0.01 ~ 0.0001**.

### Quick Start (with Trick 2)

```bash
python main.py \
  --dataset tox21 \
  --n-shot-train 10 \
  --n-shot-test 10 \
  --n-query 16 \
  --epochs 5000 \
  --eval_steps 10 \
  --pretrained 1 \
  --use_label_modulation 0 \
  --use_l2_normalize_qk 1 \
  --gpu_id 0 \
  --seed 0
```

### Run with All Tricks (Trick 1 + Trick 2)

```bash
python main.py \
  --dataset tox21 \
  --n-shot-train 10 \
  --n-shot-test 10 \
  --n-query 16 \
  --epochs 5000 \
  --eval_steps 10 \
  --pretrained 1 \
  --use_label_modulation 1 \
  --use_l2_normalize_qk 1 \
  --gpu_id 0 \
  --seed 0
```

### Run without Any Tricks (Baseline)

```bash
python main.py \
  --dataset tox21 \
  --n-shot-train 10 \
  --n-shot-test 10 \
  --n-query 16 \
  --epochs 5000 \
  --eval_steps 10 \
  --pretrained 1 \
  --use_label_modulation 0 \
  --use_l2_normalize_qk 0 \
  --gpu_id 0 \
  --seed 0
```

### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | tox21 | Dataset name: `tox21`, `sider`, `muv`, `toxcast` |
| `--n-shot-train` | 10 | Number of support shots per class (training) |
| `--n-shot-test` | 10 | Number of support shots per class (testing) |
| `--n-query` | 16 | Number of query samples per episode |
| `--epochs` | 5000 | Number of training epochs |
| `--meta-lr` | 0.001 | Meta learning rate (search range: 0.01 ~ 0.0001) |
| `--inner-lr` | 0.1 | Inner loop learning rate |
| `--batch_task` | 9 | Meta batch size (number of tasks per step) |
| `--enc_gnn` | gin | GNN backbone: `gin`, `gcn`, `gat`, `graphsage` |
| `--emb_dim` | 300 | Embedding dimension |
| `--enc_layer` | 5 | Number of GNN message passing layers |
| `--dropout` | 0.5 | Dropout ratio |
| `--pretrained` | 1 | Use pretrained GNN weights |
| `--second_order` | 1 | Use second-order MAML |
| `--use_label_modulation` | 1 | Trick 1: Label-aware value modulation (0=OFF, 1=ON) |
| `--use_l2_normalize_qk` | 1 | Trick 2: L2 normalize Q/K before attention (0=OFF, 1=ON) |
| `--gpu_id` | 7 | GPU device ID |
| `--seed` | 5 | Random seed |

## Citation

If you find this work useful, please cite:

```bibtex

@inproceedings{
li2025unimatch,
title={UniMatch: Universal Matching from Atom to Task for Few-Shot Drug Discovery},
author={Ruifeng Li and Mingqian Li and Wei Liu and Yuhua Zhou and Xiangxin Zhou and Yuan Yao and Qiang Zhang and Hongyang Chen},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=v9EjwMM55Y}
}
```
