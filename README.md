# Flow Matching & 2-Rectified Flow
**Class-conditional image generation on CIFAR-10 — implemented from scratch in PyTorch**

---

## Overview

Standard diffusion models generate images by iteratively denoising over hundreds or thousands of steps, which is slow at inference time. This project implements two techniques that address that directly.

**Flow Matching** trains a neural network to predict a velocity field that transports samples from Gaussian noise to the data distribution along straight-line paths. Unlike score-based diffusion, the training objective is simple: predict `noise − image` at each interpolated timestep `t ∈ [0, 1]`.

**Rectified Flow / 2-Rectified Flow (2RF)** takes a trained flow model and straightens its trajectories further. The key insight: if you run the first flow model on many (noise, image) pairs and collect the resulting paths, the paths between matched pairs are nearly straight. Training a second model on these re-paired samples produces trajectories straight enough to traverse accurately in **5–10 steps**, with quality comparable to 1000-step baselines.

This makes fast generation a natural consequence of the training procedure, not a post-hoc trick.

---

## Features

- Flow matching training with continuous-time sinusoidal embeddings
- Class-conditional generation with classifier-free guidance (CFG)
- Single-GPU training (`train.py`) and multi-GPU DDP training (`train_dist.py`)
- Parallel reflow pair generation across multiple GPUs (`pair_generation_dist.py`)
- Euler sampler for inference — configurable step count from 1000 down to 10
- Grid generation script for visual comparison across sampling budgets (`gen_grid.py`)

---

## Method

The pipeline has two stages:

### Stage 1 — Flow Matching

The forward process linearly interpolates between a real image `x₀` and Gaussian noise `ε`:

```
x_t = (1 − t) · x₀ + t · ε,    t ∈ [0, 1]
```

The model is trained to predict the velocity `v = ε − x₀` at each `t`. At inference, starting from pure noise, Euler integration traces the path back to the data:

```
x_{t−dt} = x_t − dt · v_θ(x_t, t, c)
```

Classifier-free guidance is applied at inference:

```
v_guided = v_uncond + s · (v_cond − v_uncond)
```

where `s` is the guidance scale and `v_uncond` uses a null class token (15% of training labels are randomly dropped).

### Stage 2 — 2-Rectified Flow

The trained Stage 1 model is used to generate 80,000 (noise → image) pairs (8,000 per class, 200-step sampling with CFG). These paired samples `(z₀, z₁)` have much straighter trajectories than random pairings. Training a second model on these pairs yields **straight enough paths to sample accurately in 10 steps**.

---

## Results

Each grid is 10×10: rows = CIFAR-10 classes (airplane → truck), columns = independent samples. CFG scale 3.0.

### Flow Matching — Effect of Sampling Steps

Generated with `cifar_flow/best_model.pt`.

| Steps | Quality | Notes |
|-------|---------|-------|
| 1000  | Best    | Near-exact integration along the flow field |
| 500   | ≈ 1000  | Visually indistinguishable from 1000 steps |
| 200   | Good    | Slight degradation at fine details |
| 100   | Good    | Noticeable but minor artifacts |
| 50    | Fair    | Visible degradation, class structure preserved |

**1000 steps**
![Flow Matching 1000 steps](assets/flow_1000steps.png)

**500 steps**
![Flow Matching 500 steps](assets/flow_500steps.png)

**200 steps**
![Flow Matching 200 steps](assets/flow_200steps.png)

**100 steps**
![Flow Matching 100 steps](assets/flow_100steps.png)

**50 steps**
![Flow Matching 50 steps](assets/flow_50steps.png)

---

### 2RF vs Flow Matching at Equal Step Budget

| Model | Steps | Quality |
|-------|-------|---------|
| Flow Matching | 50 | Fair — curved trajectories hurt with few steps |
| 2-Rectified Flow | 50 | Noticeably sharper — straight paths integrate cleanly |
| 2-Rectified Flow | 10 | Good — fast generation with minimal quality loss |

**Flow Matching @ 50 steps vs 2-Rectified Flow @ 50 steps**
![Comparison: Flow vs 2RF at 50 steps](assets/compare_flow_vs_2rf_50steps.png)

**2-Rectified Flow — 10 steps**
![2RF 10 steps](assets/2rf_10steps.png)

> Grids regenerated locally with `python gen_grid.py --all`.

---

## Repository Structure

```
FlowMatching/
├── my_model.py              # UNet architecture (conditional, time/class embeddings)
├── dataloader.py            # CIFAR-10 dataset with flow matching forward process
├── my_utils.py              # Checkpoint saving, CFG label masking
│
├── train.py                 # Stage 1: single-GPU flow matching training
├── train_dist.py            # Stage 1/2: multi-GPU DDP training
├── pair_generation_dist.py  # Stage 2: generate reflow pairs (multi-GPU)
│
├── infer.py                 # Quick inference + animation
├── gen_grid.py              # Generate 10×10 comparison grids
│
├── prepare_data.py          # Download CIFAR-10 and build cifar10_data.pkl
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/<your-username>/FlowMatching.git
cd FlowMatching
pip install -r requirements.txt
```

---

## Usage

### 1. Prepare Data

```bash
python prepare_data.py
```

Downloads CIFAR-10 and saves `cifar10_data.pkl` (~177MB).

### 2. Train — Stage 1 (Flow Matching)

Single GPU:
```bash
python train.py
```

Multi-GPU (e.g. 2 GPUs):
```bash
torchrun --nproc_per_node=2 train_dist.py
```

Checkpoints are saved to `cifar_flow/`.

### 3. Generate Reflow Pairs — Stage 2 Setup

```bash
python pair_generation_dist.py
```

Generates 80K (noise, image) pairs across 2 GPUs. Saved to `reflow_dataset/`.

### 4. Train — Stage 2 (2-Rectified Flow)

```bash
torchrun --nproc_per_node=2 train_dist.py
```

Update `weights_dir` in the config to `cifar_2RF` before running.
Checkpoints are saved to `cifar_2RF/`.

### 5. Inference

```bash
python infer.py
```

Runs 10-step generation from `cifar_2RF/best_model.pt` and displays an animated GIF.

### 6. Generate Comparison Grids

```bash
# All 7 grids (1000/500/200/100/50 steps flow + 50/10 steps 2RF) + comparison panel
python gen_grid.py --all

# Single grid
python gen_grid.py --model flow --steps 100
python gen_grid.py --model 2rf  --steps 10

# Side-by-side comparison: Flow@50 vs 2RF@50
python gen_grid.py --compare

# Custom guidance scale
python gen_grid.py --model 2rf --steps 10 --cfg 5.0
```

Grids are saved to `results/`.

---

## Technical Highlights

- **Continuous-time embeddings**: sinusoidal positional encoding scaled to [0, 1000] range, projected through a 2-layer MLP — compatible with any step count without retraining
- **Classifier-free guidance**: null class token trained with 15% label dropout; guidance scale applied at inference only, no extra model needed
- **Trajectory straightening**: the reflow stage exploits the fact that model-paired (z₀, z₁) samples are nearly collinear — making Euler integration highly accurate with very few steps
- **DDP training**: `DistributedSampler` with per-epoch seed, `all_reduce` for synchronized validation loss, clean separation of rank-0-only logging and checkpointing
- **Multi-GPU pair generation**: `mp.spawn` with per-GPU class assignments — no communication overhead, output sharded by class

---

## Future Work

- FID evaluation against CIFAR-10 test set
- Latent flow matching in a pretrained VAE's latent space (enables higher-resolution generation)
- Consistency distillation for single-step generation
- More aggressive reflow iterations (3RF, 4RF)
- DDIM-style deterministic sampling as an alternative to Euler

---

## Acknowledgements

This project draws from:

- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — Lipman et al., 2022
- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003) — Liu et al., 2022
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — Ho & Salimans, 2022
