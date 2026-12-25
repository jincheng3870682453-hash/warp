<p align="center">
  <img src="assets/logo.png" width="168" alt="WARP wire-aperture logo"/>
</p>

# WARP / WARPJEPA

**Unified Multimodal Joint-Embedding Predictive Architecture — Research Prototype**

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2f6feb.svg" alt="License MIT"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+"/></a>
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg" alt="PyTorch"/>
  <a href="https://github.com/jincheng3870682453-hash/warp/actions/workflows/ci.yml"><img src="https://github.com/jincheng3870682453-hash/warp/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/tests-38%20passing-2ea043.svg" alt="Tests passing"/>
  <img src="https://img.shields.io/badge/status-research%20prototype-8b949e.svg" alt="Research prototype"/>
  <img src="https://img.shields.io/badge/modalities-vision%20%7C%20text%20%7C%20audio%20%7C%20video-6f42c1.svg" alt="Modalities"/>
</p>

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

The package is fully trainable end-to-end and includes configurations, checkpoints, evaluation, and inference commands.

**v0.5 correction (2026-12-25):** the previously reported weak vision–text alignment was traced to a **dataset-split bug**, not an architectural limitation. In `SyntheticMultimodalDataset`, random class prototypes (`vision_tpl`, `token_tpl`) were generated from the split `seed` (train `seed=0`, eval `seed=999`), so the same class index had **unrelated visual templates (cosine ~0.02) and completely different token sequences (0% token overlap)** in train and eval. Audio and video templates were deterministic across seeds, which is why only the audio–video branch appeared to align. With shared class prototypes (`prototype_shared=True` by default), independent sample noise per split, and the unchanged model architecture, all 12 cross-modal retrieval directions reach 97.1%–100% class-level accuracy at 100 epochs (`mean` 99.38%), and the 3-seed 60-epoch audit mean is 99.52%. See `results/omni_alignment_audit.json` and `technical-report.md` section 11 for the full 3-seed audit and scope caveats.

### 2.3 Anti-collapse regularizer geometry and closed-loop latent planning (v0.6)

Following Yann LeCun's 2026-12-24 remark that **choosing the anti-collapse regularizer remains an open design question** for JEPA, we built a closed-loop planning stress test with **redundant latent capacity** (16 latent dimensions for an 8-dimensional state manifold) and **unpredictable observation noise** (24 fresh Gaussian background dimensions per frame). Pure-JEPA training never uses state labels or observation reconstruction; planning is closed-loop MPC in latent space using target-encoder embeddings only.

在 16 维冗余潜空间（内禀状态维度仅 8）、σ_n=3 强不可预测观测噪声下（2 个混合矩阵 Q × 5 seeds = 每格 10 次独立运行）：**经典硬 InfoNCE + MSE 的对比式 JEPA 拿到 10/10 满分**——闭环潜空间 MPC 规划成功率 **100%**、held-out 因子读出 **100%**、同状态跨噪声余弦一致性 **0.9999**、潜有效秩自发稳定在 **8.01**。软目标对比变体（w=5.0）同样 10/10 满分；连 MSE 都不加的纯对比预测 JEPA 表征读出也是 100%（规划 95.5%）。相比之下 VICReg(w=0.5) 规划均值 **78.3%**（min 39.5%）、SIGReg(w=0.5) 仅 **10.1%**（潜空间被噪声灌满，同状态余弦 0.038），而 **JEPA-off（预测下一原始观测）虽然表征读出高达 100.0%，规划成功率却只有 19.1%**（潜空间被噪声污染导致规划能量失真）。

Mechanistic finding: variance-matching (`VICReg`) and distribution-matching (`SIGReg`) regularizers impose a fixed marginal geometry on **all** latent coordinates; when capacity is redundant and noise is present, spare coordinates get filled with noise (for SIGReg, same-state latent cosine drops to ~0.04 and effective rank fills all 16 dimensions). Contrastive predictive regularization (`predictive_infonce` in `warp.py`, standard hard InfoNCE `soft=False` being the most stable in this protocol) only requires retrieving the paired target among the batch — it places **no per-dimension variance floor**, so noise directions are actively repelled and the effective rank self-organizes to ~8.01. Full results and JEPA-off controls are in `technical-report.md` section 12 and `results/jepa_collapse_geometry_audit.json`.

### 2.4 Latent phase physics: restoring-force exponents, 3^m topological quantization, group representations, and nucleation (v0.7)

Moving from engineering-level regularizer selection to **model-level phase physics** of JEPA (4 ternary factors `Z_3^4`, 81 discrete states, orthogonal linear mixing, 24 Gaussian nuisance channels, 16-D redundant latent space). Full derivations, proofs, 800+ runs of raw data and boundaries are in `technical-report.md` section 13 and `results/jepa_phase_*.json`.

- **Restoring-force exponent theorem (α).** Along `z(δ) = δ·g`, `F(δ) = −⟨∇_z L, g⟩`. Smooth reflection-even regularizers satisfy `∇R(0)=0`, so `F(δ) ∝ δ` (**α = +1**): SIGReg measures **α = 0.9999**, smooth second-moment `mom2` **α = 1.00**. An affine active std-hinge (VICReg) gives **α = 0** (constant force, exact measured `0.9939` at both δ=10⁻⁴ and 10⁻³), and a log-det covariance barrier gives **α = −1** (divergent restoring force, measured `10.6×` increase per 10× shrink). This explains why Gaussian-matching SIGReg cannot pull a model out of collapse on its own.
- **Prior–symmetry mismatch produces a "fake-healthy" noise-fluid phase (P1).** A deterministic encoder maps a discrete state to a discrete random variable; forcing a continuous `N(0, I)` prior (SIGReg) on a discrete 81-state world forces continuous observation noise into latents. For SIGReg λ ≥ 0.1, latent effective rank is **15.94/16** and std ≈ 1 (looks healthy to rank/variance monitors), yet linear readout is only **5.4–9.7%** (untrained random encoder baseline: **5.0%**) and MPC planning is **~10%** (random-action policy: **7.6%**). In contrast, contrastive InfoNCE crystallizes a **discrete lattice phase (P2)**: 81 discrete clusters, unsupervised KMeans(81) **ARI = 1.000 / purity = 1.0** on all 9 runs, effective rank **~8.05**, `l_topo` ≈ 0.01, and encoder noise-channel weights pruned to **0.018** vs signal **8.89** (per-channel weight ratio **825×** vs ~1.03 at init).
- **Label-free 3^m topological quantization.** Without prescribing cluster count `k` or using labels, the Betti-0 single-linkage dominant plateau height lands on `{3, 9, 27, 81} = 3^m` (`m` preserved ternary factors) in **20 of 21** wide-plateau (`width ≥ 0.3`) C1 models, vs **7 of 33** for narrow plateaus (**Fisher exact p = 9.3 × 10⁻⁸**). Effective rank is uncorrelated with planning across runs (`corr(plan, erank) = −0.033` on C1, `0.036` on scan), while label-free `k_topo` (`0.724`) and `KMeans ARI` (`0.736`) track planning strongly.
- **Spontaneous C₃ / D₃ irreducible-representation geometry.** The local rules `s' = m·s + b (mod 3)` (`m ∈ {1,2}`) generate **AGL(1, Z₃) ≅ D₃**, the symmetry group of an equilateral triangle. In P2, each factor's 3 centroids form an equilateral triangle in its own 2D plane (**4 mutually orthogonal subspaces**: off-diagonal overlap **0.0007**, angle std **2.88°**, norm CV **2.6%**), and learned single-factor transition maps in the 8-D centroid subspace have eigenvalues on the **unit circle** (mean modulus **1.000**) at **multiples of 60°** (mean error **0.0011°**). Non-trivially (unlike linear additivity), a **nonlinear GELU MLP encoder without final LayerNorm** also self-organizes orthogonal 2D subspaces and 120° triangles (`overlap = 0.0002`, `angle_std = 1.57°`, additive `R² = 0.99998` on its converged run).
- **Non-equilibrium memory: hysteresis, self-unlearning, remanence and contrastive nucleation.** At dwell ΔT = 800 steps, `mom2`/`vic` show wide hysteresis loops (mean up/down branch readout gap **0.55 / 0.58**, max **0.93 / 0.84**): descending branches stay at readout **100%** where ascending branches drop to **14–40%**. From scratch at tiny weights (`mom2`/`vic` λ=0.003), readout peaks at **0.94 at step 500** and then *unlearns itself* to **0.07–0.13 at step 4000**. Yet starting from a pre-crystallized lattice, **all 51/51 tested target fields sustain readout ≥ 0.99 for 3000 steps — including turning anti-collapse off entirely (`bare λ=0`, pure MSE) (3/3 at readout 1.000, plan 1.000)**. Using contrastive pre-crystallization as a *seed* and switching back to unchanged `sigreg λ=0.1` reaches and holds **readout 1.000 / plan 0.99–1.00** over 3600 steps (from-scratch at step 4000: readout **0.306**, plan **0.518**). On **blind unseen mixing matrices Q∈{992,993} and unseen seeds {5,6,7}** at equal total budget (3000 steps), 200-step seeding improves `sigreg λ=0.1` planning from **0.237 → 0.709** and readout from **0.194 → 0.624**, winning **6/6 pairs** (Wilcoxon p=0.031, paired t-test p=0.00043).

Boundary note: nucleated SIGReg (`λ=0.1`) reaches 100% *linear* readout but retains fluid-like single-sample spread (`erank ≈ 15.9`, cross-noise cosine ≈ 0.45) rather than freezing into a P2 crystal. Results are demonstrated on controlled discrete/AR(1) factor worlds, not yet on large pixel V-JEPA models; novelty is stated relative to literature we retrieved (see section 13 of `technical-report.md`).

![Latent phase diagram](results/phase_figures/fig1_restoring_force_and_phase_diagram.png)

## 3. Repository Structure

```text
.
├── warpjepa/                   Unified multimodal JEPA package
│   ├── model.py                Encoders, shared predictor, EMA targets
│   ├── data.py                 Synthetic paired dataset and loader interface
│   ├── train.py                Training, evaluation, linear probe
│   └── __main__.py             CLI: train / eval / predict
├── assets/                     Logo (SVG/PNG) and social preview generated by code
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

All 38 unit tests pass.

### 5.4 v0.5 JEPA audit scripts (dataset bug, collapse vs. prediction, JEPA-loss controls)

```bash
# Cross-modal alignment audit (legacy vs fixed dataset split, instance vs soft-target InfoNCE)
python research/omni_alignment_audit.py --workers 2 --threads 2

# Pure-JEPA collapse vs predictor generalization + JEPA-loss on/off controls (252 runs)
python research/pure_jepa_bias_audit.py --workers 4
```

### 5.5 v0.6 anti-collapse geometry & planning audit

```bash
# Closed-loop latent MPC planning under observation noise (150 runs by default)
python research/jepa_collapse_geometry_audit.py --workers 4
```

### 5.6 v0.7 JEPA latent-phase physics

All experiments share one self-contained module `research/jepa_phase_physics.py` (reuses `NoisyMixedWorld`/`JEPAPlannerModel` from `jepa_collapse_geometry_audit.py`; `--ckpt-dir` caches the 54 C1 checkpoints so downstream rescue/nucleation/sustain parts run directly from the shipped checkpoints or retrain missing ones automatically).

```bash
# Exact restoring-force curves + untrained random-encoder baseline (seconds)
python research/jepa_phase_physics.py --part forces,random_base --workers 4

# Individual parts: crystal, scan, rescue, hysteresis, gauss, nucleation, mlp, blind, sustain
python research/jepa_phase_physics.py --part crystal,blind,sustain --workers 4

# Full reproduction from scratch (hours on CPU with 4 workers)
python research/jepa_phase_physics.py --part all --workers 4 --retrain

# Machine-generated summary statistics and publication figures from existing JSONs
python research/summarize_phase_physics.py --results-dir results
python research/plot_jepa_phases.py --results-dir results
```

## 6. Model Checkpoints

| Path | Description |
|---|---|
| `results/real_mnist_cnn_jepa_30ep.pt` | CNN-JEPA, 30 epochs, 96.28% linear probe |
| `results/real_mnist_cnn_jepa.pt` | CNN-JEPA, 15 epochs |
| `results/real_mnist_cnn_pilot.pt` | CNN-JEPA, 5-epoch pilot |
| `results/real_mnist_jepa_model.pt` | Patch-based JEPA |
| `checkpoints/omni_jepa_smoke.pt` | Historical four-modality checkpoint (trained before the prototype-sharing fix) |
| `checkpoints/omni_jepa_smoke_fixed.pt` | v0.5 four-modality checkpoint trained with shared class prototypes (`results/omni_smoke_fixed.json`) |

See `MANIFEST.md` and `SHA256SUMS` for the complete inventory and file hashes.

## 7. Scope and Limitations

- MNIST is a small grayscale benchmark. The 96.28% result is a research baseline, not state of the art.
- The unified multimodal framework trains on paired synthetic data in the provided configuration. After fixing the prototype-sharing bug, strong cross-modal alignment is demonstrated across all four modality pairs **for 10 class-prototype templates**; this is a class-consistent synthetic benchmark, not open-vocabulary or fine-grained real-world multimodal alignment.
- On pure JEPA in the mixed-observation world, strong VICReg removes representation collapse (`z_t -> s_t` linear readout 1.000) but does not by itself guarantee accurate next-state prediction from `z_hat` on unseen factor combinations.
- The anti-collapse geometry finding in section 2.3 is demonstrated on a controlled ternary-factor world with linear orthogonal mixing plus i.i.d. Gaussian background channels and a bilinear action cell. It isolates *why* geometric regularizers fill redundant dimensions with noise and *when* JEPA latent planning outperforms raw-observation prediction (JEPA-off); transferring the exact threshold behavior to high-dimensional pixel CNNs requires separate verification.
- Theoretical results (P1, P2, P3) apply to restricted settings described in `technical-report.md`.
- No result in this repository implies general intelligence, guaranteed 100% accuracy, or a complete solution to JEPA.

## 8. Documentation

- `technical-report.md` — methodology, derivations, experimental protocols, results, limitations
- `MANIFEST.md` — complete file inventory
- `results/v03_summary.md` — ablation and mixed-observation study
- `results/v04_followup.md` — review of public SADL / INTACT / LeWM implementations and replication notes

## 9. License

MIT License. See `LICENSE`.

## 6. 本地电脑（RTX 4060 8GB / 32GB RAM / i5-12400F）一键开跑

本仓库已内置面向本地 Windows / Linux 电脑的一键环境配置与 4060 视觉相变实验脚本（无需手动调参，支持断点续跑）：

```powershell
# Windows PowerShell（需先安装 Python 3.11 64-bit 与最新 NVIDIA 驱动）
powershell -ExecutionPolicy Bypass -File scripts\local_pc\setup_windows.ps1
powershell -ExecutionPolicy Bypass -File scripts\local_pc\run_4060.ps1 -Preset quick
```

可选参数：`-Preset smoke|quick|full`（视觉相变网格规模）、`-CpuRepro`（用 i5-12400F 5 进程复现线性相物理）、`-TrainMnistCnn`（在 4060 上训练真实 MNIST CNN-JEPA）。
Linux / WSL2 对应脚本为 `scripts/local_pc/setup_linux.sh` 与 `scripts/local_pc/run_4060.sh`。
新增视觉实验模块：`research/visual_phase_crystallization.py`（32×32 RGB 四因子三态世界 + 外观干扰 + CNN 编码器 + BN 投影头 + bf16 AMP），预实验数据见 `results/jepa_phase_visual_pilot.json`。
