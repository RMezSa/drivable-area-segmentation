# Drivable Area Segmentation Using U-Net

Binary semantic segmentation of drivable areas in road scenes using a U-Net implemented from scratch with TensorFlow and Keras.

## Overview

The model takes an RGB road image and predicts a binary segmentation mask identifying drivable areas.

It uses a subset of the BDD100K dataset, combining the original *Direct* and *Alternative* drivable-area classes into a single foreground class.

## Model

The architecture is a U-Net with:

- Three encoder stages with 16, 32, and 64 filters.
- A 128-filter bottleneck.
- Three decoder stages using transposed convolutions and skip connections.
- A final sigmoid layer for pixel-wise binary classification.

The model has **482,033 trainable parameters** and processes images at 256×256 resolution.

Training uses Adam, Binary Cross-Entropy, and a batch size of 8.

## Dataset

Dataset: [BDD100K](https://github.com/bdd100k/bdd100k)

We use 1,100 image-mask pairs:

| Split | Images |
|---|---:|
| Training | 800 |
| Validation | 150 |
| Test | 150 |

The dataset is not included in this repository. Selected images and annotations are downloaded from an [unofficial BDD100K mirror](https://huggingface.co/datasets/dronefreak/BDD100K-Drivable-Area-Segmentation).

The file `data/manifest.json` stores the selected samples and their splits.

## Experiments

Two experiments were performed:

1. **Baseline:** U-Net trained without augmentation.
2. **Data Augmentation:** the same architecture trained with random horizontal flips and brightness/contrast adjustments.

Both experiments used the same initial model weights and training configuration.

| Experiment | Best Validation IoU |
|---|---:|
| Baseline | **0.6487** |
| Data Augmentation | 0.5910 |

Data augmentation did not improve validation IoU in this experiment, so the baseline was selected for final evaluation.

## Test Results

The selected model was evaluated on 150 held-out test images.

| Metric | Result |
|---|---:|
| Foreground IoU | 0.6227 |
| Dice coefficient | 0.7675 |
| Pixel Accuracy | 0.9198 |

These results are specific to the selected BDD100K subset and should not be interpreted as performance across all driving scenarios.

## Setup

Python 3.12 and an NVIDIA GPU are recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the selected dataset:

```bash
python src/prepare_data.py
```

Open the notebook:

```bash
jupyter notebook notebooks/drivable_area.ipynb
```

The notebook contains data exploration, preprocessing, model implementation, training, comparison, evaluation, and inference.

## Trained Model

The selected model is saved at:

`results/final_model.keras`

It can be loaded using:

```python
from tensorflow import keras

model = keras.models.load_model("results/final_model.keras")
```

The notebook also includes `predict_drivable_area()`, which generates probability and binary masks from an RGB image.

## Limitations

The model was trained on a relatively small subset of BDD100K. Resizing images to a square resolution introduces aspect-ratio distortion, and the binary formulation does not distinguish between different types of drivable areas.

Predicted drivable regions are not a guarantee of safe autonomous navigation.

## References

Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020.

[BDD100K official repository](https://github.com/bdd100k/bdd100k)