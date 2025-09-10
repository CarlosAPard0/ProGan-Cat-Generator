# 🐱 ProGan Cat Generator

This repository contains an **amateur implementation** of a **Progressive Growing GAN (ProGAN)** based on the paper **"Progressive Growing of GANs for Improved Quality, Stability, and Variation"** by T. Karras et al. (2017): [https://arxiv.org/pdf/1710.10196](https://arxiv.org/pdf/1710.10196)

> ⚠️ **Note:** This project was created for self-learning purposes. Due to GPU limitations, training was performed up to a **maximum resolution of 128×128**.

---

## 📖 What is ProGAN?

ProGAN is a training technique for GANs that *progressively grows* the generator and discriminator during training:

* Training begins at a very low resolution (e.g., **4×4**).
* New layers are gradually added to both networks as training progresses until the target resolution is reached.
* Fade-in (alpha) and stabilized blocks are used to smooth the transition between resolutions.

Benefits: more stable training and better final image quality compared to training a single large network from scratch.

---

## 📁 Project structure

```
ProGan-Cat-Generator/
├── config/
│   └── settings.py                    # Centralized configuration
├── data/
│   ├── dataset.py                     # Progressive dataset management
│   └── preprocessing.py               # Image preprocessing functions
├── layers/
│   ├── equalize_learning_rate.py      # EqualizeLearningRate layer
│   ├── pixel_normalization.py         # PixelNormalization layer
│   └── minibatch_stddev.py            # MinibatchSTDDEV layer
├── models/
│   ├── blocks.py                      # Reusable blocks (upsample/downsample)
│   ├── generators.py                  # Generator architectures
│   └── discriminators.py              # Discriminator architectures
├── training/
│   ├── losses.py                      # WGAN-GP loss functions
│   ├── trainer.py                     # Main training class (ProgressiveGANTrainer)
│   └── utils.py                       # Training utilities
├── utils/
│   ├── model_utils.py                 # model_builder and helpers
│   └── inference.py                   # Inference / generation helper
├── scripts/
│   ├── train.py                       # Training script (CLI)
│   └── generate.py                    # Generation / preview script (CLI)
├── requirements.txt                   # Project dependencies
└── README.md                           # This file
```

---

## 🔧 Dataset

This project used the Kaggle **Cat Dataset** by `crawford`:

[https://www.kaggle.com/datasets/crawford/cat-dataset](https://www.kaggle.com/datasets/crawford/cat-dataset)

### Folder structure expected for progressive training

Before training, you must generate a progressive dataset layout. Example structure (each folder contains images resized to that resolution):

```
dataset/
├── dataset_4/
├── dataset_8/
├── dataset_16/
├── dataset_32/
├── dataset_64/
└── dataset_128/
```

**Create folders (Linux/macOS):**

```bash
mkdir -p dataset/dataset_{4,8,16,32,64,128}
```

**Create folders (Windows PowerShell):**

```powershell
foreach ($r in 4,8,16,32,64,128) { New-Item -ItemType Directory -Path "dataset/dataset_$r" }
```

You can use ImageMagick, Pillow or a small script to resize and populate each folder from your master images.

---

## ⚙️ Requirements

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

(`requirements.txt` is expected at the repository root.)

---

## 🚀 Usage

### Generation examples

```bash
# Basic generation: 100 images at 128x128
python scripts/generate.py --resolution 128 --num_images 100

# Generate only a preview grid
python scripts/generate.py --resolution 128 --grid_only

# Generation with custom settings
python scripts/generate.py --resolution 256 --num_images 1000 --batch_size 32 --output_dir my_cats

# Reproducible generation with seed
python scripts/generate.py --resolution 128 --num_images 50 --seed 42

# Use a specific model (example path)
python scripts/generate.py --model_path models6/128x128_generator.h5 --num_images 200
```

### Training examples

```bash
# Train from scratch
python scripts/train.py --start_resolution 4 --start_epoch 1

# Resume an existing run
python scripts/train.py --resume --start_resolution 128 --start_epoch 500

# Train on specific GPU (if multiple GPUs present)
python scripts/train.py --gpu_id 1 --max_epochs 2000

# Start training from a specific resolution
python scripts/train.py --start_resolution 64 --start_epoch 1
```

---

## 📈 Results


![Sample Results](https://raw.githubusercontent.com/CarlosAPard0/ProGan-Cat-Generator/main/test/grid_0002_scores_-11.0_-8.0.png)




---

## 📝 Notes

* Training was limited to **128×128** due to GPU constraints.
* The repository contains helper code to save grids, checkpoints (`models/`), and logs.



