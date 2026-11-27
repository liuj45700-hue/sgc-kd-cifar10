# SGC-KD: Student-Guided Complementary Knowledge Distillation

A compact, self-contained PyTorch framework that reproduces and benchmarks several
Knowledge Distillation (KD) strategies on **CIFAR-10**, including the proposed
**SGC-KD (Student-Guided Complementary KD)** method.

The project trains two heterogeneous teachers — a *logit teacher* and a *feature
teacher* — and distills their complementary knowledge into a lightweight
**ResNet-20** student. SGC-KD fuses **logit-based distillation** from Teacher A with
**feature-based distillation** from Teacher B, using **student-guided dynamic weights**
and **GradNorm-based loss balancing** to decide, on the fly, how much each teacher
should contribute.

> Built for quick, single-GPU empirical comparisons. Everything (teacher training,
> student training, evaluation, logging) runs from a single script.

---

## Table of Contents

- [Highlights](#highlights)
- [Repository Structure](#repository-structure)
- [Method: SGC-KD](#method-sgc-kd)
- [Supported Distillation Modes](#supported-distillation-modes)
- [Models](#models)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Command-line Arguments](#command-line-arguments)
- [Outputs](#outputs)
- [Tips & Notes](#tips--notes)
- [License](#license)

---

## Highlights

- **7 distillation modes in one script**: `ce`, `kd`, `fitnet`, `ca_mkd`, `aekd_lite`, `sgc_kd`, `rl_gate`.
- **Two complementary teachers**: a strong logit teacher + a feature-rich teacher.
- **Student-Guided weighting**: per-teacher gates (`wA`, `wB`) derived from the student's *own* loss, normalized and floored so both teachers always contribute.
- **GradNorm loss balancing**: dynamically rescales the logit and feature loss weights to keep both signals learning at a healthy rate.
- **Magnitude balancing + KD warmup**: stabilizes training across loss terms of different scales.
- **Two ready-to-run scripts**: a *full* configuration and a *quick* configuration for fast iteration.

---

## Repository Structure

```
.
├── sgc_kd_cifar10.py          # Full experiment (larger teachers, more epochs)
├── sgc_kd_cifar10_quick.py    # Quick validation (smaller/faster teachers)
├── checkpoints/               # Trained teacher & student weights (auto-created)
│   ├── teacherA.pth
│   ├── teacherB.pth
│   └── student_<mode>.pth
└── logs/                      # Per-mode metrics CSV (auto-created)
    └── <mode>_metrics.csv
```

| File | Teacher A (logit) | Teacher B (feature) | Student | Default epochs |
|------|-------------------|---------------------|---------|----------------|
| `sgc_kd_cifar10.py` | ResNet-44 | VGGSmall (width=64) | ResNet-20 | 120–160 |
| `sgc_kd_cifar10_quick.py` | ResNet-32 | VGGSmall (width=32) | ResNet-20 | 60 (teachers) / 160 (student) |

Use the **quick** script for fast prototyping and the **full** script for more accurate
final comparisons.

---

## Method: SGC-KD

SGC-KD assumes the two teachers are **complementary**: Teacher A is good at the final
decision boundary (logits) while Teacher B carries rich intermediate representations
(features). Rather than naively summing the two distillation losses, SGC-KD lets the
**student guide** how much each signal matters at every step:

1. **Per-teacher gating.** The student's own CE loss (for logits) and its feature-MSE
   (for features) are turned into gates via a temperature-scaled sigmoid:
   `wA = sigmoid(CE / tau)`, `wB = sigmoid(MSE / tau)`. A large student error against a
   teacher means *that* teacher still has a lot to teach, so its gate rises.
2. **Normalization with a floor.** The gates are normalized (`wA + wB = 1`) and a
   minimum floor is applied so neither teacher is ever fully switched off.
3. **GradNorm lambda balancing.** The global weights `lambdaA` / `lambdaB` are rescaled
   every few hundred batches based on gradient norms and relative loss-decrease rates,
   keeping the logit and feature objectives from one dominating the other.
4. **Magnitude balancing + warmup.** Losses of different scales are divided by moving
   averages, and the KD term is suppressed for the first few epochs (`warmup`) so the
   student first learns the task on its own.

The final objective has the form:

```
loss = CE / m_ce  +  kd_scale * ( lambdaA * wA * KL / m_log  +  lambdaB * wB * MSE / m_feat )
```

where `kd_scale` is 0 during warmup and 1 afterwards.

---

## Supported Distillation Modes

| Mode | Type | Description |
|------|------|-------------|
| `ce` | Baseline | Student-only Cross-Entropy (no distillation). |
| `kd` | Logit | Hinton KD — soft-target logit distillation from Teacher A. |
| `fitnet` | Feature | FitNet-style feature/hint distillation from Teacher B. |
| `ca_mkd` | Multi-teacher | Confidence-Aware Multi-Teacher KD (label-guided, logit-based). |
| `aekd_lite` | Multi-teacher | AEKD-inspired consensus weighting (label-free, agreement-based; simplified). |
| `sgc_kd` | **Ours** | Student-Guided Complementary KD: logits from Teacher A + features from Teacher B with student-driven dynamic weights + GradNorm. |
| `rl_gate` | Multi-teacher | Lightweight MLP-gated weighting (a proxy/stand-in for RL-gated weighting, *not* true RL). |

---

## Models

- **Student:** ResNet-20 (CIFAR variant, base width 16).
- **Teacher A (logit teacher):** ResNet-44 (full) / ResNet-32 (quick).
- **Teacher B (feature teacher):** VGGSmall, width=64 (full) / width=32 (quick).
- A small **adapter** aligns the student feature maps to Teacher B's feature maps
  (channel + spatial) for the feature-KD term.

---

## Installation

Requires Python 3.8+ and a CUDA-capable GPU (CPU also works but is slow).

```bash
# clone the repository
git clone https://github.com/liuj45700-hue/sgc-kd-cifar10.git
cd sgc-kd-cifar10

# create an environment (optional but recommended)
conda create -n sgckd python=3.10 -y
conda activate sgckd

# install dependencies
pip install torch torchvision numpy
```

Pick a PyTorch build matching your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/).

> CIFAR-10 is downloaded automatically to `./data` on first run.

---

## Quick Start

```bash
# 1) Train the two teachers ONCE
python sgc_kd_cifar10_quick.py --train_teachers --teacher_epochs 60 --device cuda

# 2) Train the student with SGC-KD
python sgc_kd_cifar10_quick.py --mode sgc_kd --epochs 160 \
    --T 4.0 --lambdaA 1.0 --lambdaB 5.0 --ema 0.9 --device cuda
```

Trained weights land in `checkpoints/` and metrics in `logs/sgc_kd_metrics.csv`.

---

## Usage

Run every experiment from the same script by switching `--mode`.

```bash
# Baselines
python sgc_kd_cifar10.py --mode ce     --epochs 120 --device cuda
python sgc_kd_cifar10.py --mode kd     --epochs 120 --T 4.0 --lambdaA 1.0 --device cuda
python sgc_kd_cifar10.py --mode fitnet --epochs 120 --lambdaB 5.0 --device cuda

# Multi-teacher baselines
python sgc_kd_cifar10.py --mode ca_mkd    --epochs 120 --T 4.0 --device cuda
python sgc_kd_cifar10.py --mode aekd_lite --epochs 120 --T 4.0 --device cuda
python sgc_kd_cifar10.py --mode rl_gate   --epochs 160 --T 4.0 --gate_hidden 64 --device cuda

# SGC-KD (proposed)
python sgc_kd_cifar10.py --mode sgc_kd --epochs 160 \
    --T 4.0 --lambdaA 1.0 --lambdaB 5.0 --ema 0.9 --device cuda
```

**Workflow:** train the teachers first (`--train_teachers`) once. The checkpoints are
reused automatically by every subsequent `--mode` run; you only need to retrain them if
you change the teacher configuration.

---

## Command-line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--device` | `cuda` if available else `cpu` | Compute device. |
| `--data` | `./data` | Dataset root (CIFAR-10 auto-downloads here). |
| `--batch_size` | `128` | Mini-batch size. |
| `--epochs` | `160` | Student training epochs. |
| `--lr` | `0.1` | Initial learning rate (SGD). |
| `--wd` | `5e-4` | Weight decay. |
| `--seed` | `42` | Random seed (for reproducibility). |
| `--train_teachers` | off | Train & save Teacher A and Teacher B, then exit. |
| `--teacher_epochs` | script-specific | Teacher training epochs (quick script). |
| `--mode` | `sgc_kd` | One of `ce`, `kd`, `fitnet`, `ca_mkd`, `aekd_lite`, `sgc_kd`, `rl_gate`. |
| `--T` | `4.0` | Distillation temperature. |
| `--lambdaA` | `1.0` | Global scale for the logit-KD term. |
| `--lambdaB` | `5.0` | Global scale for the feature-KD term. |
| `--ema` | `0.9` | EMA momentum used in weighting/statistics. |
| `--warmup` | `10` | Epochs during which the KD term is suppressed. |
| `--gate_hidden` | `64` | Hidden size of the gate MLP (`rl_gate`). |
| `--feat_level_student` | `2` | Which student feature stage to distill from. |
| `--no_mag_balance` | off | Disable magnitude balancing of loss terms. |

*(Available flags may differ slightly between the full and quick scripts — run with
`--help` to see the exact set for each.)*

---

## Outputs

- **Checkpoints** (`checkpoints/`): `teacherA.pth`, `teacherB.pth`, and `student_<mode>.pth`.
- **Metrics** (`logs/<mode>_metrics.csv`): per-epoch `train_loss`, `train_acc`,
  `test_loss`, `test_acc`, the mean teacher weights `wA_mean` / `wB_mean`, and the
  active `T`, `lambdaA`, `lambdaB`, and `mode`.

Load the CSV into pandas for quick plotting:

```python
import pandas as pd
df = pd.read_csv("logs/sgc_kd_metrics.csv")
df.plot(x="epoch", y=["test_acc", "train_acc"])
```

---

## Tips & Notes

- **Always train teachers first.** The student modes expect `checkpoints/teacherA.pth`
  and `checkpoints/teacherB.pth` to exist.
- **Reproducibility:** the full script pins cuDNN to deterministic mode; the quick
  script enables `cudnn.benchmark` for speed at the cost of bit-exact reproducibility.
- **`rl_gate` is a proxy.** It is a lightweight MLP gate meant as a stand-in for
  RL-based weighting, not a true reinforcement-learning method.
- **`aekd_lite` is simplified.** It captures the agreement/consensus weighting idea of
  AEKD rather than a full reimplementation.
- Tune `--T`, `--lambdaA`, `--lambdaB`, and `--warmup` for best results on your GPU.

---

## License

This project is provided for research and educational use. If you reuse ideas or code,
please provide appropriate attribution.

---

*Built with PyTorch + torchvision on CIFAR-10.*
