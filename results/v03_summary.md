## A. Aligned-input ablation (K=4, factor tokens shown to model, 1200 steps, 3 seeds)

Same architecture and 6,099 parameters for every row; only loss terms change. Exact = all four factors correct on 260 held-out pairs.

| Variant | JEPA | Whiten | Sparse | N=32 exact | N=64 exact | gate diagonal (N=64) | latent eff. rank (N=32) |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 0.5 | 0.05 | 2e-03 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | 7.97 |
| no whiten | 0.5 | 0.00 | 2e-03 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | 7.94 |
| no sparse | 0.5 | 0.05 | 0e+00 | 0.991 ± 0.016 | 1.000 ± 0.000 | 0.671 | 7.97 |
| no JEPA | 0.0 | 0.05 | 2e-03 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 | 7.97 |
| sparse only | 0.0 | 0.00 | 2e-03 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.999 | 7.82 |
| JEPA only | 0.5 | 0.00 | 0e+00 | 0.991 ± 0.016 | 1.000 ± 0.000 | 0.653 | 7.95 |
| whiten only | 0.0 | 0.05 | 0e+00 | 0.732 ± 0.128 | 0.963 ± 0.064 | 0.422 | 7.97 |
| CE only | 0.0 | 0.00 | 0e+00 | 0.763 ± 0.123 | 0.958 ± 0.060 | 0.416 | 7.82 |

Findings: **sparse-only (1.000 at N=32/64) matches full; JEPA-only is 0.991 at N=32 and 1.000 at N=64; whitening-only stays at 0.732/0.963, close to CE-only 0.763/0.958.** In this aligned supervised toy, whitening contributes no measurable accuracy gain and JEPA is not required once sparsity is present. Sparse term is the only component that pushes action gates to diagonal (0.376 → 0.999).

## B. Mixed observations: no factor tokens, no factor labels in the loss (K=4, 1500 steps, 3 seeds)

Observations are `x = Q·flatten(one_hot(state))` with a fixed random orthogonal 12×12 Q. The loss only predicts the next mixed observation. Targets are used solely for evaluation and post-hoc linear probes. 260 unseen global combinations.

| Model | Params | N=32 | N=64 | N=128 | N=256 |
|---|---:|---:|---:|---:|---:|
| Bilinear-WARP sparse only | 468 | 0.427 ± 0.156 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Bilinear-WARP obs only | 468 | 0.241 ± 0.050 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Bilinear-WARP full | 468 | 0.367 ± 0.099 | 0.623 ± 0.361 | 0.733 ± 0.231 | 0.932 ± 0.118 |
| Bilinear-WARP no sparse | 468 | 0.195 ± 0.053 | 0.690 ± 0.294 | 0.821 ± 0.177 | 0.938 ± 0.107 |
| Full bilinear (unfactorized) | 720 | 0.499 ± 0.073 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Dense residual | 1252 | 0.136 ± 0.014 | 0.804 ± 0.249 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Direct MLP | 1308 | 0.106 ± 0.011 | 0.447 ± 0.021 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| WARP-MLP sparse only | 1380 | 0.046 ± 0.017 | 0.721 ± 0.219 | 0.922 ± 0.085 | 0.672 ± 0.329 |
| WARP-MLP full | 1380 | 0.038 ± 0.010 | 0.246 ± 0.089 | 0.986 ± 0.024 | 0.896 ± 0.096 |

Representation diagnostics (mean over 3 seeds; probes are diagnostic only and never used for training):

| Model | N=64 probe specificity | N=128 probe specificity | N=256 probe specificity | N=64 gate selectivity | N=128 gate selectivity | N=256 gate selectivity |
|---|---:|---:|---:|---:|---:|---:|
| Bilinear-WARP sparse only | 0.773 | 0.764 | 0.841 | 0.764 | 0.838 | 0.942 |
| Bilinear-WARP obs only | 0.769 | 0.733 | 0.781 | 0.568 | 0.517 | 0.625 |
| Bilinear-WARP full | 0.623 | 0.729 | 0.781 | 0.649 | 0.776 | 0.829 |
| Bilinear-WARP no sparse | 0.650 | 0.703 | 0.726 | 0.629 | 0.702 | 0.722 |
| WARP-MLP sparse only | 0.488 | 0.658 | 0.717 | 0.504 | 0.730 | 0.895 |
| WARP-MLP full | 0.425 | 0.741 | 0.668 | 0.437 | 0.611 | 0.605 |

Findings: at **N=32**, unfactorized full bilinear (0.499) beats factorized bilinear sparse-only (0.427); obs-only is 0.241. At **N=64**, bilinear sparse-only, bilinear obs-only and full bilinear reach 1.000; bilinear full (obs+JEPA+whiten+sparse) is only 0.623 and bilinear no-sparse only 0.690, so auxiliary JEPA/whitening terms hurt at fixed steps in this supervised setting. At **N=128**, dense residual and direct MLP also reach 1.000. Factorization therefore does **not** beat the strong unfactorized bilinear baseline in sample efficiency here; its empirical advantages are **fewer parameters (468 vs 720 vs ~1.3k)** and an interpretable sparse action graph. The original MLP-WARP was slower than the bilinear version on mixed observations.

## C. Robustness across mixing matrices (N=64, 2 data seeds × 3 extra orthogonal Q; 1500 steps)

| Model | exact mean | exact min–max | gate selectivity mean | probe specificity mean |
|---|---:|---:|---:|---:|
| Bilinear-WARP sparse only | 0.917 | 0.773–1.000 | 0.537 | 0.509 |
| Bilinear-WARP obs only | 0.999 | 0.996–1.000 | 0.499 | 0.695 |
| Full bilinear (unfactorized) | 1.000 | 1.000–1.000 | — | — |
| Dense residual | 0.742 | 0.596–0.938 | — | — |

**This is the main negative result:** across the extra mixing matrices at N=64, sparse-only bilinear WARP averages ~0.917 exact and fails to reach 1.000 on some Q (min 0.773), while unfactorized full bilinear reaches 1.000 every time and obs-only averages ~0.999. The group-Lasso penalty can therefore hurt optimization under some mixes; the earlier single-Q 1.000 was not robust. Do not claim general unknown-factor recovery yet.

## D. Pure JEPA on mixed observations (no reconstruction, no state labels in training)

Training loss contains **only** latent prediction error `||z_hat_next - ema(z_next)||^2` plus optional VICReg whitening and action sparse penalty. Observation decoder is untrained and unused. `exact` below is a **post-hoc ridge linear readout** from predicted latent `z_hat` to next factor one-hots, fitted on train and evaluated on held-out test (diagnostic readout, not in training loss).

| Pure-JEPA variant | obs loss | whiten | sparse | N=64 readout exact | N=128 exact | N=256 exact | N=256 latent eff. rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| bare (no reg) | 0 | 0 | 0 | 0.300 ± 0.309 | — | — | — |
| whiten 0.05 only | 0 | 0.05 | 0 | 0.326 ± 0.226 | — | — | — |
| sparse only | 0 | 0 | 0.002 | 0.167 ± 0.105 | — | — | — |
| whiten 0.05 + sparse | 0 | 0.05 | 0.002 | 0.290 ± 0.290 | — | — | — |
| whiten 0.5 | 0 | 0.5 | 0 | 0.637 ± 0.302 | — | — | — |
| whiten 0.5 + sparse | 0 | 0.5 | 0.002 | 0.808 ± 0.202 | — | — | — |
| whiten 2.0 | 0 | 2 | 0 | 0.914 ± 0.085 | 0.963 ± 0.039 | 0.987 ± 0.022 | 7.92 |
| whiten 2.0 + sparse | 0 | 2 | 0.002 | 0.946 ± 0.093 | 0.973 ± 0.034 | 1.000 ± 0.000 | 7.93 |

Findings: without observation reconstruction, **weak whitening (0.05) collapses or underfits on 2 of 3 seeds** (N=64 mean readout 0.29–0.33). Stronger anti-collapse (whiten=2.0) lifts N=64 mean to 0.946 (with sparse) / 0.914 (without). At **N=256, pure JEPA with whiten=2.0+sparse reaches 1.000 on all three seeds** (N=128 mean 0.973). This is the first working self-supervised JEPA result in this repo, but only on the synthetic K=4 linearly mixed one-hot world; it still needs a post-hoc supervised linear readout and does not beat observation-prediction baselines in data efficiency at N=64.
