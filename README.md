# WARP / WARPJEPA

**Unified Multimodal Joint-Embedding Predictive Architecture — Research Prototype**

WARPJEPA is an open research repository investigating joint-embedding predictive architectures (JEPA) across multiple modalities. It contains a trainable multimodal framework, a self-supervised image JEPA implementation evaluated on MNIST, theoretical notes, ablation studies, and complete experimental records including negative results.

> **Project status:** research prototype. The repository does not claim to solve JEPA or achieve general intelligence.

---

## 1. Overview

The project explores an alternative to next-token prediction: learning latent representations by predicting future or missing information in an abstract embedding space. The repository provides:

- **WARPJEPA**: an installable PyTorch framework for joint training over vision, text, audio, and video.
- **CNN-JEPA**: a self-supervised image model trained and evaluated on real MNIST images.
- **WARP cell / CAWM**: minimal latent-transition models with anti-collapse and sparse action-gating objectives, together with analytical and numerical verification.
- **Experimental records**: all training logs, raw JSON results, checkpoints, and negative findings.

## 2. Key Results

### 2.1 Real-image self-supervised JEPA (MNIST)

Training uses no labels and no pixel reconstruction. A CNN encoder observes an image with one quadrant masked and predicts the EMA target encoder's representation of the clean image. VICReg is applied to prevent representation collapse. Evaluation uses a frozen encoder with a linear probe.

| Item | Value |
|---|---|
| Dataset | MNIST |
| Training images | 20,000 (unlabeled during representation training) |
| Model parameters | 177,088 |
| Training | 30 epochs, CPU, ~516 s |
| Frozen linear-probe accuracy (10k probe split) | **96.28%** |
| Latent effective rank | 66.32 / 128 |
| Checkpoint | `results/real_mnist_cnn_jepa_30ep.pt` |

Additional checkpoints and earlier results are retained under `results/`.

### 2.2 Unified multimodal framework

`warpjepa` implements modality-specific encoders mapped into one shared latent space, a shared predictor conditioned on target modality, EMA target encoders, VICReg anti-collapse regularization, and symmetric InfoNCE cross-modal alignment.

| Modality | Encoder |
|---|---|
| Vision | 2D CNN |
| Text | Token embedding + Transformer encoder |
| Audio | 1D CNN |
| Video | Shared per-frame CNN + temporal pooling |

The package is fully trainable end-to-end and includes configurations, checkpoints, evaluation, and inference commands. On the built-in synthetic paired dataset (1,024 samples, 100 epochs), audio–video retrieval reaches 87%/94% class-level accuracy, while vision and text alignment remain weak. These results validate the engineering pipeline and the audio–video branch only; they do not establish general multimodal alignment.

## 3. Repository Structure

```text
.
├── warpjepa/                   Unified multimodal JEPA package
│   ├── model.py                Encoders, shared predictor, EMA targets
│   ├── data.py                 Synthetic paired dataset and loader interface
│   ├── train.py                Training, evaluation, linear probe
│   └── __main__.py             CLI: train / eval / predict
├── configs/omni_smoke.json     Four-modality training configuration
├── checkpoints/                Multimodal smoke-test checkpoint
├── research/
│   ├── real_image_jepa.py      Patch-based self-supervised JEPA
│   ├── real_image_jepa_cnn.py  CNN-JEPA on MNIST
│   ├── eval_cnn_jepa_full_probe.py
│   ├── warp_ablation.py        Loss-component ablations
│   ├── warp_mixed_observation.py
│   ├── warp_regularizers.py    SIGReg / capacity regularizers
│   ├── verify_p1.py            Numerical verification (NumPy)
│   ├── verify_p2.py
│   └── *.md                    Theory notes and experiment summaries
├── results/                    Checkpoints, raw JSON, CSV, figures
├── warp.py                     WARP cell and bilinear action cell
├── test_*.py                   Unit tests
├── MANIFEST.md                 Complete repository manifest
├── SHA256SUMS                  File checksums
├── technical-report.md         Full technical report
└── LICENSE                     MIT
```

## 4. Installation

```bash
python -m pip install -e .
```

Requires Python >= 3.10 and PyTorch. For the image experiments, install `torchvision` and `Pillow`; MNIST is downloaded automatically by `torchvision.datasets.MNIST`.

## 5. Usage

### 5.1 Unified multimodal JEPA

```bash
# Train (saves checkpoint to checkpoints/omni_jepa_smoke.pt)
python -m warpjepa train --config configs/omni_smoke.json

# Resume from checkpoint
python -m warpjepa train --config configs/omni_smoke.json \
  --resume checkpoints/omni_jepa_smoke.pt

# Evaluate retrieval and linear probes
python -m warpjepa eval --config configs/omni_smoke.json

# Produce latent embeddings for a small batch
python -m warpjepa predict --config configs/omni_smoke.json
```

To use a custom dataset, save a dictionary of tensors containing keys `vision`, `text`, `audio`, `video` (and optionally `label`) and set `"data_path"` in the configuration.

### 5.2 Real-image JEPA on MNIST

```bash
python research/real_image_jepa_cnn.py \
  --unlabeled 20000 --epochs 30 --batch 128 \
  --out results/real_mnist_cnn_jepa.json \
  --save-model results/real_mnist_cnn_jepa.pt
```

### 5.3 Tests and numerical verification

```bash
python -m unittest discover -s . -p "test_*.py" -v
python research/verify_p1.py
python research/verify_p2.py
```

All 14 unit tests pass.

## 6. Model Checkpoints

| Path | Description |
|---|---|
| `results/real_mnist_cnn_jepa_30ep.pt` | CNN-JEPA, 30 epochs, 96.28% linear probe |
| `results/real_mnist_cnn_jepa.pt` | CNN-JEPA, 15 epochs |
| `results/real_mnist_cnn_pilot.pt` | CNN-JEPA, 5-epoch pilot |
| `results/real_mnist_jepa_model.pt` | Patch-based JEPA |
| `checkpoints/omni_jepa_smoke.pt` | Four-modality WARPJEPA smoke checkpoint |

See `MANIFEST.md` and `SHA256SUMS` for the complete inventory and file hashes.

## 7. Scope and Limitations

- MNIST is a small grayscale benchmark. The 96.28% result is a research baseline, not state of the art.
- The unified multimodal framework trains on paired synthetic data in the provided configuration. Strong alignment is currently demonstrated only for the audio–video pair.
- Theoretical results (P1, P2, P3) apply to restricted settings described in `technical-report.md`.
- No result in this repository implies general intelligence, guaranteed 100% accuracy, or a complete solution to JEPA.

## 8. Documentation

- `technical-report.md` — methodology, derivations, experimental protocols, results, limitations
- `MANIFEST.md` — complete file inventory
- `results/v03_summary.md` — ablation and mixed-observation study
- `results/v04_followup.md` — review of public SADL / INTACT / LeWM implementations and replication notes

## 9. License

MIT License. See `LICENSE`.

Portions of the research were developed with AI assistance. All numerical results were produced by executing the scripts in this repository and are recorded under `results/`.
