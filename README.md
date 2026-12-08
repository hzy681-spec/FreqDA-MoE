<div align="center">

# FreqDA-MoE

### Frequency-Decoupled Adaptation With Scale-Band Experts for Semi-Supervised Remote Sensing Segmentation

**Zhangyu He**<sup>1</sup>, **Rui Sun**<sup>2</sup>, **Yujia Chen**<sup>1</sup>, **Bingzhou Wang**<sup>1</sup>, **Aibing Li**<sup>1</sup>, **Tianzhu Zhang**<sup>1*</sup>

<sup>1</sup>University of Science and Technology of China &emsp; <sup>2</sup>Tsinghua University  
<sup>*</sup>Corresponding Author: `tzzhang@ustc.edu.cn`

<!-- Uncomment the badges below once the paper link / DOI is published -->
<!-- [![arXiv](https://img.shields.io/badge/arXiv-xxxx.xxxxx-b31b1b.svg)](https://arxiv.org/abs/xxxx.xxxxx) -->
<!-- [![IEEE Xplore](https://img.shields.io/badge/IEEE%20TMM-Paper-00629B.svg)](https://ieeexplore.ieee.org/) -->

[![Project Page](https://img.shields.io/badge/Project%20Page-FreqDA--MoE-1d4ed8?logo=githubpages&logoColor=white)](https://hzy681-spec.github.io/FreqDA-MoE/)
[![Datasets](https://img.shields.io/badge/Google%20Drive-Datasets%20(5%20Benchmarks)-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1x5yP5zVPOSxQc2e_b1LwWE0y_-lxENxl?usp=sharing)
[![Checkpoints](https://img.shields.io/badge/Google%20Drive-Trained%20Checkpoints-34A853?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1PdVz5vMGoRJpOK1hSvKWizkg1ufOwwm1?usp=sharing)
[![SAM Pretrained](https://img.shields.io/badge/Google%20Drive-SAM%20ViT--B%20Weights-FBBC05?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1vHiZOADeLiPbA9_HvpD5C2bL-_TJrcJ5?usp=sharing)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

<img src="figures/framework_sub.png" alt="FreqDA-MoE Framework" width="100%" />

</div>

---

## Overview

Official PyTorch implementation of **FreqDA-MoE**, a unified frequency-decoupled teacher–student framework built on a frozen LoRA-adapted SAM ViT-B encoder for semi-supervised remote sensing semantic segmentation.

FreqDA-MoE addresses two coupled challenges in remote sensing imagery—**within-dataset low-frequency spectral appearance shifts** and **extreme cross-class object scale variations**—from a unified spectral perspective:

- **Amplitude-Phase Decoupling (APD):** Interpolates the low-frequency Fourier amplitude of an unlabeled image toward references drawn from a labeled-image FIFO amplitude bank while preserving the original phase spectrum, synthesizing phase-anchored appearance interventions.
- **Phase-Anchored Pseudo-Labeling (PAP):** Audits teacher prediction stability across independent APD probes and weights unlabeled supervision by confidence and cross-probe agreement (<i>w<sub>i</sub></i> = <b>1</b>[<i>c<sub>i</sub></i> ≥ τ] · <i>c<sub>i</sub></i> · ρ<sub><i>i</i></sub>), filtering out overconfident yet appearance-fragile pseudo-labels.
- **Scale-Band Mixture of Experts (SB-MoE) & Band-Conditioned Decoder:** Decomposes SAM features into complementary equal-area radial 2D DCT bands (<i>N</i> = 3), routes them densely to receptive-field-matched experts (7×7, 5×5, 3×3), and injects band-conditioned context into class tokens through a two-way transformer decoder.
- **Lightweight & Pure PyTorch:** Only **4.44M trainable parameters** (out of 94.11M total; 206.95 GFLOPs at 512×512), implemented in pure PyTorch with minimal dependencies (no `mmcv` or `mmsegmentation` required).

<details>
<summary><b>Click to view Motivation & Module Schematics (APD, PAP, SB-MoE)</b></summary>
<br>

<p align="center">
  <img src="figures/figure1.png" alt="Motivation" width="85%" />
  <br>
  <em>Motivation: (a) Pronounced within-dataset low-frequency Fourier-amplitude dispersion on WHDLD vs. Cityscapes; (b) Extreme intra-image cross-class scale variation.</em>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/APD.png" alt="Amplitude-Phase Decoupling (APD)" width="100%" />
      <br>
      <em>(a) Amplitude-Phase Decoupling (APD)</em>
    </td>
    <td align="center" width="50%">
      <img src="figures/PAP.png" alt="Phase-Anchored Pseudo-Labeling (PAP)" width="100%" />
      <br>
      <em>(b) Phase-Anchored Pseudo-Labeling (PAP)</em>
    </td>
  </tr>
</table>

<p align="center">
  <img src="figures/SB-MoE.png" alt="Scale-Band Mixture of Experts (SB-MoE)" width="78%" />
  <br>
  <em>(c) Scale-Band Mixture of Experts (SB-MoE) with Radial DCT Decomposition and Per-Pixel Routing</em>
</p>

</details>

---

## Installation

1. **Clone the Repository**

```bash
git clone https://github.com/hzy681-spec/FreqDA-MoE.git
cd FreqDA-MoE
```

2. **Create Environment & Install Dependencies**

```bash
conda create -n freqda-moe python=3.9 -y
conda activate freqda-moe

# Install PyTorch matching your CUDA version (example: CUDA 12.1 / 12.4)
# See https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install remaining minimal dependencies
pip install -r requirements.txt
```

> **Note:** FreqDA-MoE only depends on `torch`, `torchvision`, `numpy`, and `Pillow`. All experiments in the paper were conducted on a single NVIDIA RTX 3090 GPU (24 GB).

---

## Prepare Data

We evaluate FreqDA-MoE on five remote-sensing semantic segmentation benchmarks. All five prepared datasets are open-sourced on [Google Drive](https://drive.google.com/drive/folders/1x5yP5zVPOSxQc2e_b1LwWE0y_-lxENxl?usp=sharing), and the exact image-level semi-supervised splits are provided in `splits/`.

| Dataset | Native Size | Classes | Train Pool | Val | Labeled Protocols (Labeled / Unlabeled) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WHDLD** | 256×256 | 6 | 3,952 | 988 | `5%` (198 / 3,754), `10%` (395 / 3,557) |
| **LoveDA** | 1024×1024 | 7 | 3,353 | 838 | `5%` (168 / 3,185), `10%` (335 / 3,018) |
| **ISPRS Potsdam** | 512×512 | 6 | 4,924 | 548 | `5%` (246 / 4,678), `10%` (492 / 4,432) |
| **MER (Mars-Seg)** | 1024×1024 | 9 | 851 | 213 | `1_8` (106 / 745), `1_4` (212 / 639) |
| **GID-15** | 512×512 | 15 | 2,736 | 684 | `1_8` (342 / 2,394), `1_4` (684 / 2,052) |

After downloading from [Google Drive](https://drive.google.com/drive/folders/1x5yP5zVPOSxQc2e_b1LwWE0y_-lxENxl?usp=sharing), organize the `data/` directory as follows:

```text
FreqDA-MoE
├── ...
├── data
│   ├── WHDLD
│   │   ├── images
│   │   └── labels
│   ├── LOVEDA
│   │   ├── images
│   │   └── labels
│   ├── POTSDAM
│   │   ├── images
│   │   └── labels
│   ├── MER
│   │   ├── images
│   │   └── labels
│   └── GID
│       ├── images
│       └── labels
```

---

## Pretrained Weights & Model Zoo

### 1. Pretrained SAM ViT-B Backbone (Required for Training)

Download `sam_vit_b_01ec64.pth` from [Google Drive](https://drive.google.com/drive/folders/1vHiZOADeLiPbA9_HvpD5C2bL-_TJrcJ5?usp=sharing) and place it under `backbone/`:

```text
FreqDA-MoE
└── backbone
    └── sam_vit_b_01ec64.pth
```

### 2. Trained FreqDA-MoE Checkpoints (5 Datasets, 10 Protocols)

All trained checkpoints across the five benchmarks are available on [Google Drive](https://drive.google.com/drive/folders/1PdVz5vMGoRJpOK1hSvKWizkg1ufOwwm1?usp=sharing). Place downloaded weights under `checkpoints/` (or pass `--checkpoint PATH/TO/best.pth` directly):

```text
FreqDA-MoE
└── checkpoints
    ├── WHDLD/{5%, 10%}/best.pth
    ├── LOVEDA/{5%, 10%}/best.pth
    ├── POTSDAM/{5%, 10%}/best.pth
    ├── MER/{1_8, 1_4}/best.pth
    └── GID/{1_8, 1_4}/best.pth
```

---

## Training

Make sure `backbone/sam_vit_b_01ec64.pth` is in place (or specify `--sam-checkpoint PATH/TO/sam_vit_b_01ec64.pth`). All architectural settings (SAM ViT-B + rank-4 LoRA + 3-band SB-MoE + band-conditioned two-way transformer decoder) are fixed to the paper defaults.

```bash
# WHDLD (5% or 10%)
python train.py --dataset WHDLD --ratio 10% --data-root data --device 0

# LoveDA (5% or 10%)
python train.py --dataset LOVEDA --ratio 10% --data-root data --device 0

# ISPRS Potsdam (5% or 10%)
python train.py --dataset POTSDAM --ratio 10% --data-root data --device 0

# MER (1_8 or 1_4)
python train.py --dataset MER --ratio 1_4 --data-root data --device 0

# GID-15 (1_8 or 1_4; --dataset GID or GID-15 are both accepted)
python train.py --dataset GID-15 --ratio 1_4 --data-root data --device 0
```

<details>
<summary><b>Default Training Hyperparameters (CLI Arguments in <code>train.py</code>)</b></summary>

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--crop` | `512` | Training crop and evaluation resize resolution |
| `--batch-size` | `4` | Mini-batch size per dataloader |
| `--total-iters` | `80000` | Total training iterations (<i>T</i>) |
| `--eval-every` | `1000` | Validation interval in iterations |
| `--lr` / `--wd` | `1e-3` / `1e-4` | AdamW initial learning rate and weight decay |
| `--ema-alpha` | `0.999` | Maximum EMA teacher decay |
| `--conf-thresh` | `0.95` | PAP confidence threshold (τ) |
| `--num-probe` | `2` | Number of independent teacher APD probes (<i>M</i>) |
| `--apd-radius` / `--apd-beta` | `0.1` / `0.5` | Low-frequency APD radius ratio (δ) and mixing bound (β) |
| `--bank-size` | `128` | Labeled-amplitude FIFO memory bank size (|<i>B<sub>A</sub></i>|) |
| `--lambda-fix` / `--lambda-apd` / `--lambda-bal` | `1.0` / `1.0` / `0.01` | Loss weights (λ<sub>fix</sub>, λ<sub>apd</sub>, λ<sub>bal</sub>) |
| `--sequential-backward` | `False` | Optional flag to release each view graph sequentially to save GPU memory |

</details>

Checkpoints (`best.pth`, `latest.pth`), training logs (`train.log`), and per-validation metrics (`metrics.csv`) are saved under `exp/<DATASET>/<RATIO>/` (or `--save-dir`).

---

## Evaluation

Evaluate any trained FreqDA-MoE checkpoint (EMA teacher) on the benchmark validation splits:

```bash
python test.py \
  --dataset WHDLD \
  --ratio 10% \
  --data-root data \
  --checkpoint checkpoints/WHDLD/10%/best.pth \
  --device 0
```

If checkpoints follow the `checkpoints/<DATASET>/<RATIO>/best.pth` layout, `--checkpoint` can be omitted and will be auto-discovered.

---

## Inference & Visualization

Run `predict.py` to generate raw class-index masks (`*_ids.png`), RGB colorized predictions (`*_pred.png`), and side-by-side comparison panels with legends (`*_visual.png`):

```bash
# Batch inference on a benchmark validation split
python predict.py \
  --dataset POTSDAM \
  --ratio 10% \
  --data-root data \
  --checkpoint checkpoints/POTSDAM/10%/best.pth \
  --output-dir outputs/POTSDAM_10% \
  --device 0

# Single-image inference (with optional --label for side-by-side GT comparison)
python predict.py \
  --dataset WHDLD \
  --checkpoint checkpoints/WHDLD/10%/best.pth \
  --image path/to/image.jpg \
  --label path/to/label.png \
  --output-dir outputs/single_vis \
  --device 0
```

---

## Main Results

Quantitative performance of **FreqDA-MoE** across all five benchmarks and ten labeled-ratio protocols (all metrics in %, evaluated with EMA teacher at 512×512):

| Dataset | Protocol | mIoU (%) | mF1 (%) | Kappa (%) | Trainable Params | Inference FLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WHDLD** | 5% / 10% | **61.57** / **63.14** | **74.46** / **75.82** | **76.65** / **77.84** | 4.44M | 206.95G |
| **LoveDA** | 5% / 10% | **59.59** / **62.42** | **73.91** / **76.44** | **68.52** / **70.91** | 4.44M | 206.95G |
| **ISPRS Potsdam** | 5% / 10% | **75.41** / **80.69** | **84.21** / **88.74** | **85.85** / **88.21** | 4.44M | 206.95G |
| **MER (Mars-Seg)** | 1/8 / 1/4 | **58.63** / **61.19** | **70.16** / **73.37** | **70.76** / **74.19** | 4.44M | 206.95G |
| **GID-15** | 1/8 / 1/4 | **76.83** / **79.98** | **86.13** / **88.21** | **89.86** / **91.27** | 4.44M | 206.95G |

### Qualitative Comparison

<p align="center">
  <img src="figures/vis_all.png" alt="Qualitative Comparison Across All Five Benchmarks" width="100%" />
  <br>
  <em>Qualitative comparison across WHDLD, LoveDA, ISPRS Potsdam, MER, and GID-15 against Suponly and eight state-of-the-art semi-supervised methods.</em>
</p>

<details>
<summary><b>Click to view Per-Dataset Qualitative Results (WHDLD, LoveDA, Potsdam, MER, GID-15)</b></summary>
<br>

- **WHDLD**
  ![WHDLD Visualization](figures/vis_whdld.png)
- **LoveDA**
  ![LoveDA Visualization](figures/vis_loveda.png)
- **ISPRS Potsdam**
  ![Potsdam Visualization](figures/vis_potsdam.png)
- **MER (Mars-Seg)**
  ![MER Visualization](figures/vis_mer.png)
- **GID-15**
  ![GID-15 Visualization](figures/vis_gid.png)

</details>

---

## Project Structure

```text
FreqDA-MoE/
├── backbone/                 # Place pretrained sam_vit_b_01ec64.pth here
├── dataset/
│   └── rs_semi.py            # Dataset metadata, palettes, and loaders for 5 RS benchmarks
├── figures/                  # Framework, module, and visualization figures
├── models/
│   ├── freq_disentangle.py   # Amplitude-Phase Decoupling (APD) & FIFO amplitude bank
│   ├── scale_band_moe.py     # Radial 2D DCT Scale-Band MoE & routing balance loss
│   ├── freqda_model.py       # SAM ViT-B + LoRA + Band-Conditioned Decoder
│   └── semi_engine.py        # EMA teacher, Phase-Anchored Pseudo-Labeling (PAP), losses
├── segment_anything/         # Minimal SAM ViT-B encoder & TwoWayTransformer components
├── splits/                   # Official semi-supervised splits for WHDLD, LoveDA, Potsdam, MER, GID
├── utils/
│   └── utils_metrics.py      # Online confusion-matrix metrics (mIoU, mF1, OA, Kappa, mPA)
├── train.py                  # Semi-supervised training entry
├── test.py                   # Standalone evaluation script
├── predict.py                # Standalone inference & visualization script
├── requirements.txt          # Python environment dependencies
└── README.md
```

---

## Acknowledgements

This codebase builds upon the image encoder and two-way transformer components of [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything), and follows the remote-sensing semi-supervised benchmark splits popularized by [Co2S](https://github.com/XavierJiezou/Co2S). We sincerely thank the authors for open-sourcing their code and benchmarks.

---

## Citation

If you find this code or our models useful in your research, please consider citing:

```bibtex
@article{he2026freqdamoe,
  author={He, Zhangyu and Sun, Rui and Chen, Yujia and Wang, Bingzhou and Li, Aibing and Zhang, Tianzhu},
  journal={IEEE Transactions on Multimedia},
  title={FreqDA-MoE: Frequency-Decoupled Adaptation With Scale-Band Experts for Semi-Supervised Remote Sensing Segmentation},
  year={2026}
}
```
