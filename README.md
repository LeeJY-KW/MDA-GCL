# Adversarial Graph Contrastive Learning with Topology-Aware Multimodal Fusion for Cross-Domain Emotion Recognition

## Status

| Item | Status |
|---|---|
| Research | Accepted · Knowledge-Based Systems 2026 |
| Implementation | Model, training, and evaluation; precomputed features required |

<div align="center">

**Joon Young Lee**, **Dae Hyeon Kim**, **Young-Seok Choi**<sup>*</sup>

Department of Electronics and Communications Engineering, Kwangwoon University, Seoul, Republic of Korea

![Journal](https://img.shields.io/badge/Journal-Knowledge--Based%20Systems-2f6f9f.svg)
![Status](https://img.shields.io/badge/Status-Accepted-f39c12.svg)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776ab.svg)

<sup>*</sup>Corresponding author

</div>

---

## Publication

Accepted in *Knowledge-Based Systems*, 2026.

Joon Young Lee and Dae Hyeon Kim contributed equally. Final volume, article number, and DOI will be added when available.

## Overview

This repository contains the single-model implementation of **Multimodal Domain Adversarial Graph Contrastive Learning (MDA-GCL)** for cross-subject and cross-session emotion recognition using electroencephalography (EEG) and eye-movement (EM) features.

MDA-GCL combines three components:

1. **Symmetric Similarity Network Fusion (SSNF)** constructs a sample-level multimodal affinity graph from EEG and EM feature views.
2. **Graph Contrastive Learning (GCL)** encourages representations that remain stable across stochastic graph perturbations.
3. **Domain-Adversarial Neural Network (DANN)** reduces subject- and session-specific domain bias.

The graph represents similarities between temporal sample windows. It is not an anatomical brain-connectivity or EEG-attention map.

## Architecture

![MDA-GCL architecture](figures/architecture.png)

*SSNF constructs a sample affinity graph; graph contrastive learning and a gradient-reversal domain classifier regularize the shared encoder.*

## Results

Accuracy (%), mean ± standard deviation, paper Table 3. **Transductive domain adaptation:** unlabeled target features participate in graph construction and normalization; target emotion labels are excluded from training and checkpoint selection. Cross-subject folds hold out one subject within a session. Cross-session folds hold out one session within a subject.

| Dataset | Cross-subject | Cross-session |
|---|---:|---:|
| SEED-IV | 76.1 ± 7.4 | 83.8 ± 8.3 |
| SEED-V | 75.6 ± 6.3 | 82.5 ± 9.1 |

### Component ablation

EEG + eye movement, selected rows from paper Table 4; accuracy (%).

| Setting | SEED-IV cross-subject | SEED-IV cross-session | SEED-V cross-subject | SEED-V cross-session |
|---|---:|---:|---:|---:|
| Without SSNF | 72.7 ± 10.4 | 82.7 ± 7.4 | 72.6 ± 7.2 | 81.9 ± 8.9 |
| Without GCL | 67.0 ± 7.9 | 73.7 ± 12.0 | 65.3 ± 8.1 | 74.5 ± 10.2 |
| Without DANN | 62.5 ± 10.8 | 77.6 ± 7.9 | 67.6 ± 7.2 | 79.4 ± 10.3 |
| MDA-GCL | 76.1 ± 7.4 | 83.8 ± 8.3 | 75.6 ± 6.3 | 82.5 ± 9.1 |

Without SSNF, the model uses the paper's naive base-graph fusion while retaining GCL and DANN.

<details>
<summary>Class-wise results</summary>

![MDA-GCL confusion matrices](figures/confusion-matrices.png)

*Left to right: SEED-IV cross-session, SEED-IV cross-subject, SEED-V cross-session, and SEED-V cross-subject.*

</details>

## Repository contents

```text
MDA-GCL/
├── configs/                    # Four dataset/protocol configurations
├── src/mda_gcl/                # Model, graph, protocol, training, and CLI code
├── tests/                      # Unit and synthetic pipeline tests
└── pyproject.toml
```

Datasets, preprocessing code, checkpoints, and experiment logs are not included. Feature arrays must be supplied separately. 

## Installation

Python 3.10 or later is required. From the repository root:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
.venv/bin/python -m mda_gcl.cli --help
```

Real training requires a CUDA-capable PyTorch environment. The synthetic smoke test can run on CPU.

## Data preparation

The runner expects externally supplied NumPy arrays:

| Dataset | Feature views | Classes | Evaluation protocols |
| --- | --- | ---: | --- |
| SEED-IV | DE, PSD, eye movement | 4 | Cross-subject, cross-session |
| SEED-V | DE, eye movement | 5 | Cross-subject, cross-session |

Dataset and path settings are defined in the four YAML files under [`configs/`](configs/); array loading and validation are implemented in [`src/mda_gcl/data.py`](src/mda_gcl/data.py).

## Quick start

Run a deterministic in-memory smoke test without dataset files:

```bash
.venv/bin/python -m mda_gcl.cli \
  --config configs/seed_v_cross_session.yaml \
  --data-root . \
  --output-dir /tmp/mda-gcl-smoke \
  --device cpu \
  --dry-run
```

Validate external arrays and protocol folds without training:

```bash
.venv/bin/python -m mda_gcl.cli \
  --config configs/seed_v_cross_session.yaml \
  --data-root /path/to/data \
  --output-dir /tmp/mda-gcl-preflight \
  --device cpu \
  --preflight-only
```

Run one complete experiment:

```bash
.venv/bin/python -m mda_gcl.cli \
  --config configs/seed_v_cross_session.yaml \
  --data-root /path/to/data \
  --output-dir /path/to/output \
  --device cuda:0
```

Available configurations:

- `configs/seed_iv_cross_subject.yaml`
- `configs/seed_iv_cross_session.yaml`
- `configs/seed_v_cross_subject.yaml`
- `configs/seed_v_cross_session.yaml`

Use the configuration matching the dataset and evaluation protocol. The CLI implementation is in [`src/mda_gcl/cli.py`](src/mda_gcl/cli.py).

## Evaluation protocol

- Source and target feature views are standardized **separately** for every fold.
- Target feature statistics may be used transductively.
- Target emotion labels are not used for graph construction, normalization, training, or checkpoint selection.
- The configured final epoch is evaluated once on the clean normalized graph.
- The same MDA-GCL architecture is used for all four dataset/protocol configurations.

## Outputs

Each completed run writes only to the requested output directory:

- `results.json`: effective configuration, provenance, fold outputs, and aggregate metrics.
- `fold_results.csv`: one row per fold with metrics, predictions, targets, and provenance.

## Local test

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m pytest -p no:cacheprovider -W error
```

## Citation

Joon Young Lee, Dae Hyeon Kim, and Young-Seok Choi. "Adversarial Graph Contrastive Learning with Topology-Aware Multimodal Fusion for Cross-Domain Emotion Recognition." *Knowledge-Based Systems*, accepted, 2026. Joon Young Lee and Dae Hyeon Kim contributed equally. Final bibliographic metadata will be added when available.
