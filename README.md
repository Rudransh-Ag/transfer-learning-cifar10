# 🧠 Transfer Learning with MobileNetV2 on CIFAR-10

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)](https://keras.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

> A complete Transfer Learning pipeline using **MobileNetV2** pre-trained on ImageNet, fine-tuned on the **CIFAR-10** dataset with ~78% test accuracy.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Architecture](#architecture)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Techniques Used](#techniques-used)
- [License](#license)

---

## Overview

This experiment demonstrates the power of **Transfer Learning** using **MobileNetV2** (pre-trained on ImageNet) applied to the CIFAR-10 classification task. The project follows a two-phase training strategy:

1. **Phase 1 — Feature Extraction**: Freeze the MobileNetV2 base and train only the custom classification head.
2. **Phase 2 — Fine-tuning**: Unfreeze the top layers of MobileNetV2 and continue training with a lower learning rate.

### Dataset
- **CIFAR-10**: 60,000 color images (32×32) in 10 classes
  - 50,000 training images
  - 10,000 test images
- Images are **resized to 96×96** to be compatible with MobileNetV2

---

## Results

| Phase | Epochs | Train Accuracy | Validation Accuracy |
|-------|--------|---------------|---------------------|
| Feature Extraction | 10 | ~70% | ~78.96% |
| Fine-tuning | 3 | ~69.74% | ~78.95% |
| **Final Test** | — | — | **~77.96%** |

### Training Curves
The notebook generates training/validation **accuracy** and **loss** plots for both phases.

---

## Architecture

```
Input (96×96×3)
    │
    ▼
Data Augmentation (RandomFlip, RandomRotation, RandomZoom, RandomContrast)
    │
    ▼
MobileNetV2 (ImageNet weights, frozen base)
    │
    ▼
GlobalAveragePooling2D
    │
    ▼
BatchNormalization
    │
    ▼
Dense(256, activation='relu')
    │
    ▼
Dropout(0.5)
    │
    ▼
Dense(10, activation='softmax')
```

**Total Parameters:** ~2.59M  
**Trainable Parameters (Phase 1):** ~333K  
**Optimizer:** Adam (lr=5e-4 → 1e-5 during fine-tuning)  
**Loss:** Sparse Categorical Crossentropy

---

## Setup & Installation

### Prerequisites

- Python 3.7+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install tensorflow matplotlib numpy jupyter
```

## Project Structure

```
transfer-learning-cifar10/
│
├── transfer_learning_cifar10.ipynb   # Main experiment notebook
├── README.md                         # Project documentation (this file)
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Files to ignore in Git
└── LICENSE                           # MIT License
```

---

## Techniques Used

| Technique | Detail |
|-----------|--------|
| **Transfer Learning** | MobileNetV2 pre-trained on ImageNet |
| **Fine-tuning** | Top 30 layers of MobileNetV2 unfrozen |
| **Data Augmentation** | Random flip, rotation, zoom, contrast |
| **Regularization** | Dropout (0.5), Batch Normalization |
| **Callbacks** | EarlyStopping (patience=3), ReduceLROnPlateau |
| **Input Resizing** | 32×32 → 96×96 using `tf.image.resize` |
| **Optimizer** | Adam with learning rate scheduling |

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

---

<p align="center">Made with ❤️ using TensorFlow & Keras</p>
