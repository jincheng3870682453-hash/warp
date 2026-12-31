"""Summarize WARP v0.3 ablation + mixed-observation experiments."""
import csv, json, os, statistics as st
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'results')
OUT = []


def load(name):
    with open(os.path.join(RES, name), encoding='utf-8') as f:
        return json.load(f)


def mean_std(vals):
    return (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)


# ---------------- aligned-input ablation ----------------
abl = load('ablation_v03.json')
labels = {
    'full': 'full', 'no_whiten': 'no whiten', 'no_sparse': 'no sparse',
    'no_jepa': 'no JEPA', 'sparse_only': 'sparse only', 'jepa_only': 'JEPA only',
    'whiten_only': 'whiten only', 'ce_only': 'CE only',
}
OUT.append('## A. Aligned-input ablation (K=4, factor tokens shown to model, 1200 steps, 3 seeds)\n')
OUT.append('Same architecture and 6,099 parameters for every row; only loss terms change. Exact = all four factors correct on 260 held-out pairs.\n')
OUT.append('| Variant | JEPA | Whiten | Sparse | N=32 exact | N=64 exact | gate diagonal (N=64) | latent eff. rank (N=32) |')
OUT.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for v, cfg in abl['config']['variants'].items():
    cells = []
    for n in [32, 64]:
        rs = [r for r in abl['rows'] if r['variant'] == v and r['n_train'] == n]
        cells.append(mean_std([r['all_exact'] for r in rs]))
    rs64 = [r for r in abl['rows'] if r['variant'] == v and r['n_train'] == 64]
    g = np.array([r['action_group_norms'] for r in rs64])
    sel = np.trace(g, axis1=1, axis2=2) / g.sum(axis=(1, 2))
    rs32 = [r for r in abl['rows'] if r['variant'] == v and r['n_train'] == 32]
    rank = st.mean([r['latent_eff_rank'] for r in rs32])
    OUT.append(f"| {labels[v]} | {cfg['jepa']:.1f} | {cfg['whiten']:.2f} | {cfg['sparse']:.0e} | "
               f"{cells[0][0]:.3f} ± {cells[0][1]:.3f} | {cells[1][0]:.3f} ± {cells[1][1]:.3f} | "
               f"{float(sel.mean()):.3f} | {rank:.2f} |")
with open(os.path.join(RES, 'ablation_v03.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['variant', 'n_train', 'exact_mean', 'exact_std', 'gate_diag_mean', 'effect_rank_mean'])
    for v in abl['config']['variants']:
        for n in [32, 64]:
            rs = [r for r in abl['rows'] if r['variant'] == v and r['n_train'] == n]
            g = np.array([r['action_group_norms'] for r in rs])
            sel = np.trace(g, axis1=1, axis2=2) / g.sum(axis=(1, 2))
            mu, sd = mean_std([r['all_exact'] for r in rs])
            w.writerow([v, n, f'{mu:.4f}', f'{sd:.4f}', f'{float(sel.mean()):.4f}', f"{st.mean([r['latent_eff_rank'] for r in rs]):.3f}"])

OUT.append('\nFindings: **sparse-only (1.000 at N=32/64) matches full; JEPA-only is 0.991 at N=32 and 1.000 at N=64; whitening-only stays at 0.732/0.963, close to CE-only 0.763/0.958.** In this aligned supervised toy, whitening contributes no measurable accuracy gain and JEPA is not required once sparsity is present. Sparse term is the only component that pushes action gates to diagonal (0.376 → 0.999).\n')

# ---------------- mixed-observation main ----------------
mix = load('mixed_full_v03.json')
labels_m = {
    'warp_full': 'WARP-MLP full', 'warp_sparse_only': 'WARP-MLP sparse only',
    'bilinear_full': 'Bilinear-WARP full', 'bilinear_obs_only': 'Bilinear-WARP obs only',
    'bilinear_sparse_only': 'Bilinear-WARP sparse only', 'bilinear_no_sparse': 'Bilinear-WARP no sparse',
    'dense_residual': 'Dense residual', 'direct_mlp': 'Direct MLP',
}
extra = load('mixed_full_bilinear_v03.json')
mix['rows'] += extra['rows']
order = ['bilinear_sparse_only', 'bilinear_obs_only', 'bilinear_full', 'bilinear_no_sparse',
         'full_bilinear', 'dense_residual', 'direct_mlp', 'warp_sparse_only', 'warp_full']
labels_m['full_bilinear'] = 'Full bilinear (unfactorized)'
OUT.append('## B. Mixed observations: no factor tokens, no factor labels in the loss (K=4, 1500 steps, 3 seeds)\n')
OUT.append('Observations are `x = Q·flatten(one_hot(state))` with a fixed random orthogonal 12×12 Q. The loss only predicts the next mixed observation. Targets are used solely for evaluation and post-hoc linear probes. 260 unseen global combinations.\n')
OUT.append('| Model | Params | N=32 | N=64 | N=128 | N=256 |')
OUT.append('|---|---:|---:|---:|---:|---:|')
for m in order:
    cells = []
    for n in [32, 64, 128, 256]:
        rs = [r for r in mix['rows'] if r['model'] == m and r['n_train'] == n]
        mu, sd = mean_std([r['all_exact'] for r in rs])
        cells.append(f'{mu:.3f} ± {sd:.3f}')
    p = [r['params'] for r in mix['rows'] if r['model'] == m][0]
    OUT.append(f'| {labels_m[m]} | {p} | ' + ' | '.join(cells) + ' |')

OUT.append('\nRepresentation diagnostics (mean over 3 seeds; probes are diagnostic only and never used for training):\n')
OUT.append('| Model | N=64 probe specificity | N=128 probe specificity | N=256 probe specificity | N=64 gate selectivity | N=128 gate selectivity | N=256 gate selectivity |')
OUT.append('|---|---:|---:|---:|---:|---:|---:|')
for m in ['bilinear_sparse_only', 'bilinear_obs_only', 'bilinear_full', 'bilinear_no_sparse', 'warp_sparse_only', 'warp_full']:
    spec = []; gate = []
    for n in [64, 128, 256]:
        rs = [r for r in mix['rows'] if r['model'] == m and r['n_train'] == n]
        spec.append(st.mean([r['specificity'] for r in rs]))
        gate.append(st.mean([r['gate_selectivity'] for r in rs]))
    OUT.append(f'| {labels_m[m]} | ' + ' | '.join(f'{v:.3f}' for v in spec) + ' | ' + ' | '.join(f'{v:.3f}' for v in gate) + ' |')

with open(os.path.join(RES, 'mixed_v03.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['model', 'params', 'n_train', 'exact_mean', 'exact_std', 'mse_mean', 'probe_specificity_mean', 'gate_selectivity_mean'])
    for m in order:
        for n in [32, 64, 128, 256]:
            rs = [r for r in mix['rows'] if r['model'] == m and r['n_train'] == n]
            if not rs: continue
            mu, sd = mean_std([r['all_exact'] for r in rs])
            spec = st.mean([r['specificity'] for r in rs if 'specificity' in r]) if any('specificity' in r for r in rs) else None
            gate = st.mean([r['gate_selectivity'] for r in rs if 'gate_selectivity' in r]) if any('gate_selectivity' in r for r in rs) else None
            w.writerow([m, rs[0]['params'], n, f'{mu:.4f}', f'{sd:.4f}', f"{st.mean([r['obs_mse'] for r in rs]):.5f}",
                        '' if spec is None else f'{spec:.4f}', '' if gate is None else f'{gate:.4f}'])

OUT.append('\nFindings: at **N=32**, unfactorized full bilinear (0.499) beats factorized bilinear sparse-only (0.427); obs-only is 0.241. At **N=64**, bilinear sparse-only, bilinear obs-only and full bilinear reach 1.000; bilinear full (obs+JEPA+whiten+sparse) is only 0.623 and bilinear no-sparse only 0.690, so auxiliary JEPA/whitening terms hurt at fixed steps in this supervised setting. At **N=128**, dense residual and direct MLP also reach 1.000. Factorization therefore does **not** beat the strong unfactorized bilinear baseline in sample efficiency here; its empirical advantages are **fewer parameters (468 vs 720 vs ~1.3k)** and an interpretable sparse action graph. The original MLP-WARP was slower than the bilinear version on mixed observations.\n')

# robust across mixing matrices
rob = []
for mseed, fname in [(992, 'mixed_robust_q992.json'), (993, 'mixed_robust_q993.json'), (994, 'mixed_robust_q994.json')]:
    d = load(fname)
    for r in d['rows']:
        r['mix_seed'] = mseed; rob.append(r)
OUT.append('## C. Robustness across mixing matrices (N=64, 2 data seeds × 3 extra orthogonal Q; 1500 steps)\n')
OUT.append('| Model | exact mean | exact min–max | gate selectivity mean | probe specificity mean |')
OUT.append('|---|---:|---:|---:|---:|')
for m in ['bilinear_sparse_only', 'bilinear_obs_only', 'full_bilinear', 'dense_residual']:
    rs = [r for r in rob if r['model'] == m]
    ex = [r['all_exact'] for r in rs]
    gs = [r['gate_selectivity'] for r in rs if 'gate_selectivity' in r]
    sp = [r['specificity'] for r in rs if 'specificity' in r]
    OUT.append(f"| {labels_m[m]} | {st.mean(ex):.3f} | {min(ex):.3f}–{max(ex):.3f} | "
               f"{(f'{st.mean(gs):.3f}' if gs else '—')} | {(f'{st.mean(sp):.3f}' if sp else '—')} |")
OUT.append('\n**This is the main negative result:** across the extra mixing matrices at N=64, sparse-only bilinear WARP averages ~0.917 exact and fails to reach 1.000 on some Q (min 0.773), while unfactorized full bilinear reaches 1.000 every time and obs-only averages ~0.999. The group-Lasso penalty can therefore hurt optimization under some mixes; the earlier single-Q 1.000 was not robust. Do not claim general unknown-factor recovery yet.\n')

# ---------------- pure JEPA ----------------
def load_opt(name):
    p = os.path.join(RES, name)
    return load(name) if os.path.exists(p) else None

pure_sets = {}
for fname in ['jepa_pure_n64.json', 'jepa_pure_strong_n64.json', 'jepa_pure_max_n128_256.json']:
    d = load_opt(fname)
    if d:
        for r in d['rows']:
            pure_sets.setdefault(r['model'], {}).setdefault(r['n_train'], []).append(r)

OUT.append('## D. Pure JEPA on mixed observations (no reconstruction, no state labels in training)\n')
OUT.append('Training loss contains **only** latent prediction error `||z_hat_next - ema(z_next)||^2` plus optional VICReg whitening and action sparse penalty. Observation decoder is untrained and unused. `exact` below is a **post-hoc ridge linear readout** from predicted latent `z_hat` to next factor one-hots, fitted on train and evaluated on held-out test (diagnostic readout, not in training loss).\n')
OUT.append('| Pure-JEPA variant | obs loss | whiten | sparse | N=64 readout exact | N=128 exact | N=256 exact | N=256 latent eff. rank |')
OUT.append('|---|---:|---:|---:|---:|---:|---:|---:|')
p_rows = [
    ('bilinear_jepa_pure_bare', 'bare (no reg)', 0.0, 0.0),
    ('bilinear_jepa_pure_white', 'whiten 0.05 only', 0.05, 0.0),
    ('bilinear_jepa_pure_sparse', 'sparse only', 0.0, 2e-3),
    ('bilinear_jepa_pure', 'whiten 0.05 + sparse', 0.05, 2e-3),
    ('bilinear_jepa_pure_white_strong', 'whiten 0.5', 0.5, 0.0),
    ('bilinear_jepa_pure_full_strong', 'whiten 0.5 + sparse', 0.5, 2e-3),
    ('bilinear_jepa_pure_white_max', 'whiten 2.0', 2.0, 0.0),
    ('bilinear_jepa_pure_full_max', 'whiten 2.0 + sparse', 2.0, 2e-3),
]
def pcell(name, n):
    rs = pure_sets.get(name, {}).get(n, [])
    if not rs: return '—'
    mu, sd = mean_std([r['readout_all_exact'] for r in rs])
    return f'{mu:.3f} ± {sd:.3f}'
for name, label, w, sp in p_rows:
    rs256 = pure_sets.get(name, {}).get(256, [])
    rank = f"{st.mean([r['latent_eff_rank'] for r in rs256]):.2f}" if rs256 else '—'
    OUT.append(f'| {label} | 0 | {w:g} | {sp:g} | {pcell(name, 64)} | {pcell(name, 128)} | {pcell(name, 256)} | {rank} |')
OUT.append('\nFindings: without observation reconstruction, **weak whitening (0.05) collapses or underfits on 2 of 3 seeds** (N=64 mean readout 0.29–0.33). Stronger anti-collapse (whiten=2.0) lifts N=64 mean to 0.946 (with sparse) / 0.914 (without). At **N=256, pure JEPA with whiten=2.0+sparse reaches 1.000 on all three seeds** (N=128 mean 0.973). This is the first working self-supervised JEPA result in this repo, but only on the synthetic K=4 linearly mixed one-hot world; it still needs a post-hoc supervised linear readout and does not beat observation-prediction baselines in data efficiency at N=64.\n')

md = '\n'.join(OUT)
with open(os.path.join(RES, 'v03_summary.md'), 'w', encoding='utf-8') as f:
    f.write(md)
print(md)
