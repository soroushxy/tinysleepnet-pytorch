# TinySleepNet-PyTorch

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A PyTorch implementation of **TinySleepNet** for automatic sleep stage scoring from raw single-channel EEG (`EEG Fpz-Cz`), faithfully reproducing the architecture, dual data augmentation, and single-stage end-to-end training pipeline proposed by Supratak & Guo (2020):

> **Supratak, A., & Guo, Y. (2020).**
> *TinySleepNet: An Efficient Deep Learning Model for Sleep Stage Scoring based on Raw Single-Channel EEG.*
> **42nd Annual International Conference of the IEEE Engineering in Medicine & Biology Society (EMBC)**, pp. 641–644.

---

## Overview

TinySleepNet streamlines DeepSleepNet by replacing the dual-branch CNN and bidirectional LSTM pre-training pipeline with a lightweight single-branch 1D CNN paired with a 1-layer unidirectional LSTM trained end-to-end in a single stage.

Key highlights implemented in this repository:
- **Single-Branch 1D CNN** for time-invariant feature extraction from 30-second raw EEG epochs (`3,000` samples @ `100 Hz`).
- **Unidirectional LSTM** (`128` hidden units) over `15`-epoch sequences (`seq_len = 15`), eliminating bidirectional buffering and residual shortcuts.
- **Dual Online Data Augmentation** refreshed every training epoch: random epoch-level signal time shifts (`±10%`, i.e., `±300` samples) and random sequence-onset skipping (`0–5` epochs).
- **Single-Stage Weighted Cross-Entropy Training** with `N1` class weighting (`1.5`), Adam optimization, gradient norm clipping, and Macro F1-based early stopping.
- **Clinical Evaluation & Visualization** including per-stage classification metrics, normalized confusion matrix heatmap, and Ground Truth vs. Predicted hypnograms.

---

## Repository Structure

```text
tinysleepnet-pytorch/
├── TinySleepNet_PyTorch.ipynb          # End-to-end training, evaluation, and visualization notebook
├── generate_tinysleepnet_notebook.py   # Generator script that builds TinySleepNet_PyTorch.ipynb
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
├── .gitignore                          # Excludes EDF/NPZ datasets, checkpoints, and cache artifacts
└── README.md                           # Project documentation
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

To execute or edit the notebook locally, also ensure Jupyter is available (`pip install notebook` or `jupyterlab`).

### 2. Dataset Setup (Sleep-EDF-20)

Download the **Sleep-EDF Expanded (Sleep Cassette)** dataset (`*PSG.edf` and matching `*Hypnogram.edf` files for subjects `SC400`–`SC419`, 39 recordings across 20 subjects).

`Config.data_dir` in `TinySleepNet_PyTorch.ipynb` automatically searches for the EDF files in the following order:
1. `./sleep_edf_20`
2. `../DeepSleepNet/sleep_edf_20`
3. `./DeepSleepNet/sleep_edf_20`
4. `./sleep_data`

Place your `*PSG.edf` and `*Hypnogram.edf` files in `./sleep_edf_20/` (or adjust `Config.data_dir`).

### 3. Preprocessing Pipeline

When running the data ingestion cells (`load_tinysleep_raw_recordings`), each recording undergoes:
1. **Channel Selection:** Extracts the single-channel `EEG Fpz-Cz` signal (`100 Hz`, `30 s` / `3,000` samples per epoch).
2. **AASM 5-Class Label Mapping:** Maps Rechtschaffen & Kales annotations to 5 stages:
   - `Sleep stage W` → `0` (`W`)
   - `Sleep stage 1` → `1` (`N1`)
   - `Sleep stage 2` → `2` (`N2`)
   - `Sleep stage 3`, `Sleep stage 4` → `3` (`N3`)
   - `Sleep stage R` → `4` (`REM`)
3. **30-Minute Wake Trimming:** Retains up to `30` minutes (`60` epochs) of wakefulness before the first non-wake epoch and after the last non-wake epoch.
4. **Per-Recording Z-Score Standardization:** Normalizes each continuous recording signal to zero mean and unit variance (`(x - mean) / (std + 1e-8)`).
5. **Subject-Wise Cross-Validation:** Splits the `20` unique subjects into `20` folds using `KFold(n_splits=20, shuffle=True, random_state=42)` via `get_subject_kfold_splits`.

### 4. Training & Evaluation

Open `TinySleepNet_PyTorch.ipynb` and run all cells sequentially to load the Sleep-EDF recordings, train Fold 1 (`cv_folds[0]`), and generate the evaluation report, normalized confusion matrix, and clinical hypnogram comparison.

To regenerate a fresh copy of the unexecuted notebook template, run:

```bash
python generate_tinysleepnet_notebook.py
```

---

## Model Architecture & Training Pipeline

### Model Architecture (`TinySleepNet`)

```text
Raw Single-Channel EEG Epoch (B * S, 1, 3000)
  │
  ├─► Conv1d(1 -> 128, k=50 [Fs/2], s=25 [Fs/4], bias=False)
  │   └─► BatchNorm1d(eps=1e-5, momentum=0.001) -> ReLU -> MaxPool1d(8, s=8) -> Dropout(0.5)
  │
  ├─► 3× [Conv1d(128 -> 128, k=8, s=1, padding='same', bias=False)
  │       -> BatchNorm1d(eps=1e-5, momentum=0.001) -> ReLU]
  │   └─► MaxPool1d(4, s=4) -> Dropout(0.5) -> Flatten
  │
  ├─► Reshape to (B, S, cnn_out_dim)
  │
  ├─► Unidirectional LSTM(input_size=cnn_out_dim, hidden_size=128, num_layers=1)
  │   └─► Dropout(0.5)
  │
  └─► Linear(128 -> 5) ──► Logits (B, S, 5)
```

- **Total Trainable Parameters:** `664,453` (verified via model summary cell).

### Training & Augmentation Details

| Component | Configuration in Code |
| :--- | :--- |
| **Input Window** | `30 s` @ `100 Hz` (`3,000` samples/epoch) |
| **Sequence Length & Batch Size** | `seq_len = 15`, `batch_size = 20` |
| **Signal Augmentation** | Uniform random shift `±10%` (`±300` samples) with edge padding |
| **Sequence Augmentation** | Random onset skip `0` to `5` epochs per recording, refreshed every epoch |
| **Loss Function** | Weighted `CrossEntropyLoss` (`W: 1.0, N1: 1.5, N2: 1.0, N3: 1.0, REM: 1.0`) |
| **Optimizer** | `Adam` (`lr = 1e-4`, `betas = (0.9, 0.999)`, `weight_decay = 1e-3`) |
| **Gradient Clipping** | Global norm clipped at `5.0` |
| **Early Stopping** | Up to `200` epochs, `patience = 30` monitoring validation Macro F1 (`val_mf1`) |

---

## Results (Fold 1 Demonstration)

The metrics below are taken directly from the executed outputs in `TinySleepNet_PyTorch.ipynb` on **Fold 1** (`cv_folds[0]`, `1,965` validation epochs across `39` loaded Sleep-EDF-20 recordings / `20` subjects, trained on `NVIDIA GeForce RTX 4060 Laptop GPU`). Early stopping triggered at **Epoch 145**, restoring the best checkpoint from **Epoch 115**.

### Overall Summary

| Metric | Value |
| :--- | :---: |
| **Overall Accuracy (ACC)** | **86.46%** |
| **Macro F1-Score (MF1)** | **80.25%** |
| **Cohen's Kappa ($\kappa$)** | **0.8217** |

### Per-Stage Classification Report

| Sleep Stage | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **W** | 0.9768 | 0.8016 | 0.8806 | 368 |
| **N1** | 0.4320 | 0.4615 | 0.4463 | 117 |
| **N2** | 0.8387 | 0.9181 | 0.8766 | 623 |
| **N3** | 0.9437 | 0.9072 | 0.9250 | 517 |
| **REM** | 0.8607 | 0.9088 | 0.8841 | 340 |
| **Macro Avg** | **0.8104** | **0.7995** | **0.8025** | 1965 |
| **Weighted Avg** | **0.8718** | **0.8646** | **0.8658** | 1965 |

---

## Citation

If you use this implementation or build upon TinySleepNet, please cite the original paper:

```bibtex
@inproceedings{supratak2020tinysleepnet,
  title     = {TinySleepNet: An Efficient Deep Learning Model for Sleep Stage Scoring based on Raw Single-Channel EEG},
  author    = {Supratak, Akara and Guo, Yike},
  booktitle = {2020 42nd Annual International Conference of the IEEE Engineering in Medicine \& Biology Society (EMBC)},
  pages     = {641--644},
  year      = {2020},
  organization = {IEEE}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
