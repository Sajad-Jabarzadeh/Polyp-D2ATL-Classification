# Polyp-D2ATL-Classification

Official implementation of **Polyp-D2ATL: Deep Domain-Adaptive Transfer Learning for Colorectal Polyp Classification under Label Distribution Shift**.

Polyp-D2ATL is a deep learning framework for colorectal polyp classification under the NICE taxonomy. The model is designed to address label distribution shift, severe class imbalance, and cross-modality generalization in colonoscopy image analysis.

## Architecture

<p align="center">
  <img src="assets/architecture_PolypD2AL.png" alt="Polyp-D2ATL Architecture" width="950"/>
</p>

Polyp-D2ATL combines a Res2Net-50 backbone, domain-adaptive transfer learning, CBAM attention, cross-layer feature fusion, GeM pooling, and a deep classification head for robust colorectal polyp classification.

## Overview

Colorectal polyp classification is clinically important for estimating malignancy risk and assisting treatment decisions. However, automated NICE classification remains challenging because public datasets often contain imbalanced class distributions, limited Type III samples, and modality variations between white-light imaging (WLI) and narrow-band imaging (NBI).

The proposed framework predicts three NICE categories:

- Type I
- Type II
- Type III

## Main Contributions

- Attention-guided multi-scale feature fusion for NICE polyp classification.
- Res2Net-50 backbone initialized with domain-adaptive segmentation pre-training.
- CBAM attention, GeM pooling, and a deep classification head for discriminative feature learning.
- Focal Loss with class-weighted alpha, label smoothing, MixUp augmentation, and batch-wise normalization.
- Training and evaluation scripts for reproducible experiments.

## Repository Structure

```text
Polyp-D2ATL-Classification/
├── README.md
├── requirements.txt
├── assets/
│   └── architecture_PolypD2AL.png
├── scripts/
│   ├── train.py
│   └── evaluate.py
└── src/
    └── polyp_d2atl/
        ├── __init__.py
        ├── data.py
        ├── losses/
        │   ├── __init__.py
        │   └── focal_loss.py
        ├── models/
        │   ├── __init__.py
        │   ├── res2net.py
        │   └── polyp_d2atl.py
        └── utils/
            ├── __init__.py
            ├── checkpoint.py
            ├── metrics.py
            └── normalization.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Sajad-Jabarzadeh/Polyp-D2ATL-Classification.git
cd Polyp-D2ATL-Classification
```

Create a Python environment:

```bash
conda create -n polyp-d2atl python=3.10 -y
conda activate polyp-d2atl
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Structure

The implementation uses `torchvision.datasets.ImageFolder`. Each split should contain one folder per class.

Expected dataset structure:

```text
PICCOLO/
├── Train/
│   ├── Type_I/
│   ├── Type_II/
│   └── Type_III/
├── Valid/
│   ├── Type_I/
│   ├── Type_II/
│   └── Type_III/
├── Internal_Test/
│   ├── Type_I/
│   ├── Type_II/
│   └── Type_III/
└── Test/
    ├── Type_I/
    ├── Type_II/
    └── Type_III/
```

The class folder names may be changed, but the same class order must be preserved across all splits.

## Model Components

Polyp-D2ATL includes the following components:

- Res2Net-50 backbone
- Domain-adaptive backbone initialization
- CBAM attention module
- Cross-layer feature fusion between intermediate and deep feature maps
- Generalized Mean Pooling
- Feature head with batch normalization, ReLU, and dropout
- Final classifier for three NICE classes

The model uses batch-wise normalization instead of fixed ImageNet normalization to better adapt to endoscopic image characteristics.

## Training

Train Polyp-D2ATL with domain-adaptive pre-trained weights:

```bash
python scripts/train.py \
  --train_dir "/path/to/PICCOLO/Train" \
  --valid_dir "/path/to/PICCOLO/Valid" \
  --output_dir "outputs/polyp_d2atl" \
  --pretrain_path "/path/to/Piccolo_MSNET-50.pth" \
  --epochs 400 \
  --warmup_epochs 5 \
  --batch_size 64 \
  --num_workers 2
```

Train without domain-adaptive pre-training:

```bash
python scripts/train.py \
  --train_dir "/path/to/PICCOLO/Train" \
  --valid_dir "/path/to/PICCOLO/Valid" \
  --output_dir "outputs/polyp_d2atl" \
  --epochs 400 \
  --warmup_epochs 5 \
  --batch_size 64 \
  --num_workers 2
```

Resume training from the latest checkpoint:

```bash
python scripts/train.py \
  --train_dir "/path/to/PICCOLO/Train" \
  --valid_dir "/path/to/PICCOLO/Valid" \
  --output_dir "outputs/polyp_d2atl" \
  --pretrain_path "/path/to/Piccolo_MSNET-50.pth" \
  --resume
```

## Evaluation

Evaluate on the internal test set:

```bash
python scripts/evaluate.py \
  --data_dir "/path/to/PICCOLO/Internal_Test" \
  --checkpoint "outputs/polyp_d2atl/checkpoint_epoch_41.pth" \
  --output_dir "outputs/internal_test" \
  --split_name "internal_test"
```

Evaluate on the external test set:

```bash
python scripts/evaluate.py \
  --data_dir "/path/to/PICCOLO/Test" \
  --checkpoint "outputs/polyp_d2atl/checkpoint_epoch_41.pth" \
  --output_dir "outputs/external_test" \
  --split_name "external_test"
```

## Outputs

Training saves:

```text
outputs/polyp_d2atl/
├── training_log.csv
├── best_model_epoch_*.pth
├── checkpoint_epoch_*.pth
└── validation_confusion_matrix_epoch_*.png
```

Evaluation saves:

```text
outputs/internal_test/
├── internal_test_metrics.csv
├── internal_test_predictions.csv
└── internal_test_confusion_matrix.png
```

or:

```text
outputs/external_test/
├── external_test_metrics.csv
├── external_test_predictions.csv
└── external_test_confusion_matrix.png
```

## Metrics

The evaluation script reports:

- Accuracy
- Macro-F1 score
- Macro precision
- Macro recall
- Matthews correlation coefficient
- Specificity
- Confusion matrix
- Per-image prediction probabilities

## Checkpoints and Data

Model checkpoints and datasets are not included in this repository.

Large files such as datasets, trained weights, checkpoints, and output folders should not be committed directly to GitHub. Recommended ignored items include:

```text
PICCOLO/
data/
dataset/
outputs/
results/
*.pth
*.pt
*.ckpt
```

## Citation

If you use this code or find this work useful, please cite:

```bibtex
@article{ghandilu2026polyp,
  title={Polyp-D2ATL: Deep Domain-Adaptive Transfer Learning for Colorectal Polyp Classification under Label Distribution Shift},
  author={Ghandilu, Sajad Jabarzadeh and Azad, Maryam Sadat Hosseini and Shokouhi, Shahriar Baradaran and Fatemizadeh, Emad},
  journal={arXiv preprint arXiv:2606.15000},
  year={2026}
}
```

## Acknowledgements

The authors thank the Basque Biobank (Biobanco Vasco) for providing access to the PICCOLO dataset.

## License

This repository is provided for academic and research purposes. For other use, please contact the authors.