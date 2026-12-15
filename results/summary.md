## Sample efficiency: held-out combinatorial generalization

Metric: exact-match accuracy on all 4 factors over 260 held-out (state, action) pairs never seen in training. Mean ± std over 3 seeds.

| N_train | CAWM | Transformer WM | Dense MLP WM |
|---:|---:|---:|---:|
| 32 | 1.000 ± 0.000 | 0.201 ± 0.060 | 0.064 ± 0.016 |
| 64 | 1.000 ± 0.000 | 0.592 ± 0.237 | 0.162 ± 0.020 |
| 128 | 1.000 ± 0.000 | 0.932 ± 0.021 | 0.632 ± 0.084 |
| 256 | 1.000 ± 0.000 | 0.990 ± 0.009 | 0.999 ± 0.002 |

Parameters: CAWM 6,099; Transformer 6,919; MLP 6,028. Training steps fixed at 1200 for all; identical data splits per seed.

## Continual adaptation: change rule of factor 2, fine-tune on 32 new samples

After 160 fine-tune steps. Mean ± std over 3 seeds.

| Model | changed-factor acc | unchanged-factors exact | all-4 exact |
|---|---:|---:|---:|
| CAWM | 0.987 ± 0.022 | 1.000 ± 0.000 | 0.987 ± 0.022 |
| Transformer WM | 0.851 ± 0.089 | 0.865 ± 0.087 | 0.747 ± 0.153 |
| Dense MLP WM | 0.456 ± 0.033 | 0.917 ± 0.026 | 0.422 ± 0.032 |

Before adaptation: changed-factor accuracy is 0.00 for all models (rule 4 is genuinely new); unchanged-factors exact is 1.00 for CAWM, 1.00 for Transformer, 0.88–0.95 for MLP (MLP had not fully learned base rules at N=256 in some seeds).

## CAWM representation diagnostics

- Effective rank of flattened slots (max intrinsic = 8 for K=4 ternary factors): mean 7.97 across all runs; standard deviation of latent features (target ≈ 1.0 under VICReg): mean 1.004.
- Learned action -> slot group norms at N=32, seed 0 (rows = slots, cols = actions):
```
2.432  0.000  0.000  0.000
0.000  2.391  0.000  0.000
0.000  0.000  2.378  0.000
0.000  0.000  0.000  2.333
```
- Diagonal mean 2.383 vs off-diagonal mean 0.000 (ratio 8034.5x): the sparse action-to-slot structure is discovered from data, not hard-coded.
