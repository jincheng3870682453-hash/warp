"""WARP v0.3: unknown-factor test with invertibly mixed observations.

The model sees x = Q * flatten(one_hot(state)), where Q is a fixed random
orthogonal matrix. It never receives per-factor input tokens or factor labels in
its training loss. The target is the next mixed observation. Ground-truth factors
are used only for evaluation and diagnostic linear probes.

This is deliberately a *linear* mixing problem, not pixels: if WARP cannot solve
this easiest unaligned case, claims about raw-perception factor discovery are
premature.
"""
import argparse, copy, itertools, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warp import WARP, BilinearActionCell, vicreg_loss
try:
    from .warp_regularizers import sigreg_loss
except ImportError:
    from warp_regularizers import sigreg_loss
try:
    from .cawm_experiment import BASE_RULES, N_STATE, RULES
except ImportError:  # direct `python research/warp_mixed_observation.py`
    from cawm_experiment import BASE_RULES, N_STATE, RULES

LOSS_VARIANTS = {
    'full':        dict(obs=1.0, jepa=0.5, whiten=0.05, sparse=2e-3),
    'obs_only':    dict(obs=1.0, jepa=0.0, whiten=0.0,  sparse=0.0),
    'sparse_only': dict(obs=1.0, jepa=0.0, whiten=0.0,  sparse=2e-3),
    'jepa_only':   dict(obs=1.0, jepa=0.5, whiten=0.0,  sparse=0.0),
    'whiten_only': dict(obs=1.0, jepa=0.0, whiten=0.05, sparse=0.0),
    'no_sparse':   dict(obs=1.0, jepa=0.5, whiten=0.05, sparse=0.0),
    'no_whiten':   dict(obs=1.0, jepa=0.5, whiten=0.0,  sparse=2e-3),
    'no_jepa':     dict(obs=1.0, jepa=0.0, whiten=0.05, sparse=2e-3),
    # Pure JEPA: NO observation reconstruction / next-state decode loss at all.
    # Only latent prediction + anti-collapse (+ optional sparse action gates).
    'jepa_pure_bare':      dict(obs=0.0, jepa=1.0, whiten=0.0,  sparse=0.0),
    'jepa_pure_white':     dict(obs=0.0, jepa=1.0, whiten=0.05, sparse=0.0),
    'jepa_pure_sparse':    dict(obs=0.0, jepa=1.0, whiten=0.0,  sparse=2e-3),
    'jepa_pure':           dict(obs=0.0, jepa=1.0, whiten=0.05, sparse=2e-3),
    'jepa_pure_white_strong': dict(obs=0.0, jepa=1.0, whiten=0.5, sparse=0.0),
    'jepa_pure_full_strong':  dict(obs=0.0, jepa=1.0, whiten=0.5, sparse=2e-3),
    'jepa_pure_white_max':    dict(obs=0.0, jepa=1.0, whiten=2.0, sparse=0.0),
    'jepa_pure_full_max':     dict(obs=0.0, jepa=1.0, whiten=2.0, sparse=2e-3),
    # SIGReg-inspired isotropic Gaussian characteristic-function anti-collapse (from public SADL/LeWM)
    'jepa_sigreg_01':         dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=0.1, sparse=0.0),
    'jepa_sigreg_05':         dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=0.5, sparse=0.0),
    'jepa_sigreg_01_sparse':  dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=0.1, sparse=2e-3),
    'jepa_sigreg_05_sparse':  dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=0.5, sparse=2e-3),
    'jepa_sigreg_2':          dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=2.0, sparse=0.0),
    'jepa_sigreg_2_sparse':   dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=2.0, sparse=2e-3),
    'jepa_sigreg_5_sparse':   dict(obs=0.0, jepa=1.0, whiten=0.0, sigreg=5.0, sparse=2e-3),
    'jepa_both_max_sparse':   dict(obs=0.0, jepa=1.0, whiten=2.0, sigreg=1.0, sparse=2e-3),
    'jepa_whiten4_sparse':    dict(obs=0.0, jepa=1.0, whiten=4.0, sigreg=0.0, sparse=2e-3),
    # INTACT-inspired local action likelihood: preserve action-recoverable changes (uses actions only).
    'jepa_white_action':      dict(obs=0.0, jepa=1.0, whiten=2.0, sparse=0.0, action_aux=1.0),
    'jepa_white_action_sparse': dict(obs=0.0, jepa=1.0, whiten=2.0, sparse=2e-3, action_aux=1.0),
    'jepa_white4_action_sparse': dict(obs=0.0, jepa=1.0, whiten=4.0, sparse=2e-3, action_aux=1.0),
    'jepa_action_only':       dict(obs=0.0, jepa=1.0, whiten=2.0, sparse=0.0, action_aux=2.0),
}


def build_world(k):
    states = np.array(np.meshgrid(*[np.arange(N_STATE)] * k, indexing='ij')).reshape(k, -1).T
    actions = np.array(np.meshgrid(*[np.arange(2)] * k, indexing='ij')).reshape(k, -1).T
    s = np.repeat(states, len(actions), axis=0)
    a = np.tile(actions, (len(states), 1))
    y = np.zeros_like(s)
    for i in range(k):
        y[:, i] = RULES[BASE_RULES[i]](s[:, i], a[:, i])
    return s, a, y


def mixing_matrix(k, seed=991):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(k * N_STATE, k * N_STATE)))
    return q.astype(np.float32)


def local_coverage(s, a, idx, k):
    return all(set(zip(s[idx, i].tolist(), a[idx, i].tolist())) ==
               {(v, u) for v in range(N_STATE) for u in range(2)} for i in range(k))


def make_split(k, q, seed, n_train, n_test):
    s, a, y = build_world(k)
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        perm = rng.permutation(len(s))
        test_idx, pool = perm[:n_test], perm[n_test:]
        train_idx = rng.choice(pool, size=n_train, replace=False)
        if local_coverage(s, a, train_idx, k):
            break
    else:
        raise RuntimeError('failed to find a split with full local support')

    def pack(idx):
        state_oh = F.one_hot(torch.as_tensor(s[idx]), N_STATE).float()
        next_oh = F.one_hot(torch.as_tensor(y[idx]), N_STATE).float()
        qt = torch.as_tensor(q)
        return dict(
            x=(state_oh.reshape(len(idx), -1) @ qt.T),
            a=torch.as_tensor(a[idx], dtype=torch.float32),
            x_next=(next_oh.reshape(len(idx), -1) @ qt.T),
            s=torch.as_tensor(s[idx], dtype=torch.long),
            y=torch.as_tensor(y[idx], dtype=torch.long),
        )
    return pack(train_idx), pack(test_idx)


class MixedWARP(nn.Module):
    def __init__(self, k, obs_dim, latent_dim=N_STATE, hidden=24, ema=0.99, action_head=False):
        super().__init__()
        self.k, self.latent_dim, self.ema = k, latent_dim, ema
        self.use_action_head = action_head
        self.encoders = nn.ModuleList([nn.Linear(obs_dim, latent_dim) for _ in range(k)])
        self.target_encoders = copy.deepcopy(self.encoders)
        for p in self.target_encoders.parameters():
            p.requires_grad_(False)
        self.cell = WARP(k, latent_dim, k, hidden)
        self.decoder = nn.Linear(k * latent_dim, obs_dim)
        if getattr(self, 'use_action_head', False):
            self.action_head = nn.Sequential(nn.Linear(2 * k * latent_dim, 32), nn.GELU(),
                                             nn.Linear(32, k))

    def encode(self, x, target=False):
        encs = self.target_encoders if target else self.encoders
        return torch.stack([enc(x) for enc in encs], dim=1)

    @torch.no_grad()
    def ema_update(self):
        for p, q in zip(self.encoders.parameters(), self.target_encoders.parameters()):
            q.mul_(self.ema).add_(p, alpha=1 - self.ema)

    def forward(self, x, a, x_next=None):
        z = self.encode(x)
        z_hat = self.cell(z, a)
        obs_hat = self.decoder(z_hat.reshape(x.shape[0], -1))
        aux = dict(z=z, z_hat=z_hat)
        if x_next is not None:
            with torch.no_grad():
                aux['z_next'] = self.encode(x_next, target=True)
            if getattr(self, 'use_action_head', False):
                m = aux['z_next'] - z.detach()  # observed latent intent (no gradient through delta)
                feat = torch.cat([z.reshape(len(z), -1), m.reshape(len(z), -1)], dim=-1)
                aux['action_logits'] = self.action_head(feat)
        return obs_hat, aux


class BilinearMixedWARP(MixedWARP):
    def __init__(self, k, obs_dim, latent_dim=N_STATE, ema=0.99, action_head=False, action_bias=False):
        super().__init__(k, obs_dim, latent_dim=latent_dim, hidden=1, ema=ema, action_head=action_head)
        self.encoders = nn.ModuleList([nn.Linear(obs_dim, latent_dim, bias=False) for _ in range(k)])
        self.target_encoders = copy.deepcopy(self.encoders)
        for p in self.target_encoders.parameters():
            p.requires_grad_(False)
        self.cell = BilinearActionCell(k, latent_dim, action_bias=action_bias)
        self.decoder = nn.Linear(k * latent_dim, obs_dim, bias=False)
        if getattr(self, 'use_action_head', False):
            self.action_head = nn.Sequential(nn.Linear(2 * k * latent_dim, 32), nn.GELU(),
                                             nn.Linear(32, k))


class DenseResidual(nn.Module):
    """Same latent width and residual idea, but no slot-wise transition."""
    def __init__(self, k, obs_dim, latent_dim=N_STATE, hidden=32):
        super().__init__()
        width = k * latent_dim
        self.encoder = nn.Linear(obs_dim, width)
        self.delta = nn.Sequential(nn.Linear(width + k, hidden), nn.GELU(), nn.Linear(hidden, width))
        nn.init.zeros_(self.delta[-1].weight); nn.init.zeros_(self.delta[-1].bias)
        self.decoder = nn.Linear(width, obs_dim)

    def forward(self, x, a, x_next=None):
        z = self.encoder(x)
        z_hat = z + self.delta(torch.cat([z, a], dim=-1))
        return self.decoder(z_hat), dict(z=z, z_hat=z_hat)


class FullBilinear(nn.Module):
    """Unfactorized bilinear baseline: every action can mix every observed dimension."""
    def __init__(self, k, obs_dim):
        super().__init__()
        self.base = nn.Linear(obs_dim, obs_dim, bias=False)
        self.effects = nn.Parameter(torch.zeros(k, obs_dim, obs_dim))

    def forward(self, x, a, x_next=None):
        per_action = torch.einsum('bd,acd->bac', x, self.effects)
        return self.base(x) + (per_action * a.unsqueeze(-1)).sum(dim=1), {}


class DirectMLP(nn.Module):
    def __init__(self, k, obs_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + k, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, obs_dim))

    def forward(self, x, a, x_next=None):
        return self.net(torch.cat([x, a], dim=-1)), {}


def make_model(name, k, q, seed):
    torch.manual_seed(seed)
    obs_dim = k * N_STATE
    if name.startswith('warp_'):
        variant = name[len('warp_'):]
        return MixedWARP(k, obs_dim), LOSS_VARIANTS[variant]
    if name.startswith('bilinear_bias_'):
        variant = name[len('bilinear_bias_'):]
        w = LOSS_VARIANTS[variant]
        return BilinearMixedWARP(k, obs_dim, action_head=bool(w.get('action_aux')), action_bias=True), w
    if name.startswith('bilinear_'):
        variant = name[len('bilinear_'):]
        w = LOSS_VARIANTS[variant]
        return BilinearMixedWARP(k, obs_dim, action_head=bool(w.get('action_aux'))), w
    if name == 'dense_residual':
        return DenseResidual(k, obs_dim), LOSS_VARIANTS['obs_only']
    if name == 'full_bilinear':
        return FullBilinear(k, obs_dim), LOSS_VARIANTS['obs_only']
    if name == 'direct_mlp':
        return DirectMLP(k, obs_dim, hidden=16 if k == 2 else 24), LOSS_VARIANTS['obs_only']
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(model, weights, data, steps, seed, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = len(data['x']); bs = min(64, n)
    model.train()
    for _ in range(steps):
        idx = rng.choice(n, size=bs, replace=False)
        x, a, target = data['x'][idx], data['a'][idx], data['x_next'][idx]
        obs_hat, aux = model(x, a, x_next=target)
        obs_loss = F.mse_loss(obs_hat, target) if weights.get('obs', 1.0) else torch.zeros(())
        loss = weights.get('obs', 1.0) * obs_loss
        if weights['jepa']:
            loss = loss + weights['jepa'] * F.mse_loss(aux['z_hat'], aux['z_next'])
        if weights['whiten']:
            loss = loss + weights['whiten'] * vicreg_loss(aux['z'])
        if weights.get('sigreg', 0.0):
            loss = loss + weights['sigreg'] * sigreg_loss(aux['z'])
        if weights['sparse']:
            loss = loss + weights['sparse'] * model.cell.group_lasso()
        if weights.get('action_aux', 0.0):
            loss = loss + weights['action_aux'] * F.binary_cross_entropy_with_logits(
                aux['action_logits'], a)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if hasattr(model, 'ema_update'):
            model.ema_update()


def probe_slots(model, train, test, k):
    """Linear probe R^2 per slot/factor; diagnostics only, never used in training."""
    with torch.no_grad():
        ztr = model.encode(train['x']).numpy()
        zte = model.encode(test['x']).numpy()
    r2 = np.zeros((k, k))
    for i in range(k):
        xtr = np.concatenate([ztr[:, i], np.ones((len(ztr), 1), dtype=np.float32)], axis=1)
        xte = np.concatenate([zte[:, i], np.ones((len(zte), 1), dtype=np.float32)], axis=1)
        for j in range(k):
            ytr = F.one_hot(train['s'][:, j], N_STATE).numpy()
            yte = F.one_hot(test['s'][:, j], N_STATE).numpy()
            coef = np.linalg.lstsq(xtr, ytr, rcond=None)[0]
            pred = xte @ coef
            sse = ((pred - yte) ** 2).sum()
            sst = ((yte - ytr.mean(axis=0, keepdims=True)) ** 2).sum()
            r2[i, j] = 1 - sse / max(sst, 1e-12)
    best = max(itertools.permutations(range(k)), key=lambda p: sum(r2[i, p[i]] for i in range(k)))
    assigned = [float(r2[i, best[i]]) for i in range(k)]
    off = [float(np.mean([r2[i, j] for j in range(k) if j != best[i]])) for i in range(k)]
    return dict(assignment=list(best), slot_factor_r2=r2.tolist(),
                assigned_r2=assigned, off_factor_r2=off,
                specificity=float(np.mean(np.asarray(assigned) - np.asarray(off))))


@torch.no_grad()
def _ridge_exact(ftr, ytr_cls, fte, yte_cls, k):
    ytr = F.one_hot(ytr_cls, N_STATE).reshape(len(ftr), -1).numpy().astype(np.float64)
    ftr_np = ftr.numpy() if torch.is_tensor(ftr) else np.asarray(ftr)
    fte_np = fte.numpy() if torch.is_tensor(fte) else np.asarray(fte)
    atr = np.concatenate([ftr_np.astype(np.float64), np.ones((len(ftr_np), 1))], axis=1)
    ate = np.concatenate([fte_np.astype(np.float64), np.ones((len(fte_np), 1))], axis=1)
    reg = 1e-3 * np.eye(atr.shape[1]); reg[-1, -1] = 0.0
    coef = np.linalg.solve(atr.T @ atr + reg, atr.T @ ytr)
    pred = (ate @ coef).reshape(len(ate), k, N_STATE).argmax(-1)
    return float((pred == yte_cls.numpy()).all(axis=1).mean()), (pred == yte_cls.numpy()).mean(axis=0).tolist()


@torch.no_grad()
def readout_probe(model, train_data, test_data, k):
    """Diagnostic ridge probes on pure-JEPA latents (never used in training loss).

    Separates three questions that a single 'readout' number conflates:
      - z_readout_all_exact:    current latent z_t -> current factors s_t (representation information);
      - znext_readout_all_exact: EMA target z_{t+1} -> next factors y (target-encoder information);
      - readout_all_exact:      predicted latent z_hat -> next factors y (predictor generalization).
    """
    ztr = model.encode(train_data['x'])
    zte = model.encode(test_data['x'])
    zhat_tr = model.cell(ztr, train_data['a'])
    zhat_te = model.cell(zte, test_data['a'])
    znext_tr = model.encode(train_data['x_next'], target=True)
    znext_te = model.encode(test_data['x_next'], target=True)
    exact, per_factor = _ridge_exact(
        zhat_tr.reshape(len(zhat_tr), -1), train_data['y'],
        zhat_te.reshape(len(zhat_te), -1), test_data['y'], k)
    z_exact, _ = _ridge_exact(
        ztr.reshape(len(ztr), -1), train_data['s'],
        zte.reshape(len(zte), -1), test_data['s'], k)
    zn_exact, _ = _ridge_exact(
        znext_tr.reshape(len(znext_tr), -1), train_data['y'],
        znext_te.reshape(len(znext_te), -1), test_data['y'], k)
    return dict(readout_all_exact=exact, readout_per_factor=per_factor,
                z_readout_all_exact=z_exact, znext_readout_all_exact=zn_exact)


@torch.no_grad()
def evaluate(model, data, q):
    obs_hat, aux = model(data['x'], data['a'])
    scores = (obs_hat @ torch.as_tensor(q)).reshape(-1, data['s'].shape[1], N_STATE)
    pred = scores.argmax(-1)
    per_factor = (pred == data['y']).float().mean(0).tolist()
    out = dict(all_exact=(pred == data['y']).all(1).float().mean().item(),
               per_factor=per_factor,
               obs_mse=F.mse_loss(obs_hat, data['x_next']).item())
    if 'z' in aux:
        z = aux['z'].reshape(len(obs_hat), -1)
        z = z - z.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(z); p = sv / sv.sum()
        out['latent_eff_rank'] = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
    if hasattr(model, 'cell'):
        out['action_group_norms'] = model.cell.action_column_norms().tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['quick', 'full'], default='quick')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='')
    ap.add_argument('--models', nargs='+', default=None)
    ap.add_argument('--sizes', type=int, nargs='+', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--mix-seed', type=int, default=991)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.mode == 'quick':
        k, sizes, seeds, steps = 2, [8, 16], [0], 1200
        names = ['warp_full', 'warp_sparse_only', 'bilinear_full', 'bilinear_obs_only',
                 'bilinear_sparse_only', 'dense_residual', 'full_bilinear', 'direct_mlp']
    else:
        k, sizes, seeds, steps = 4, [32, 64, 128, 256], [0, 1, 2], 1500
        names = ['warp_full', 'warp_sparse_only', 'bilinear_full', 'bilinear_obs_only',
                 'bilinear_sparse_only', 'bilinear_no_sparse', 'dense_residual', 'full_bilinear', 'direct_mlp']
    if args.models is not None: names = args.models
    if args.sizes is not None: sizes = args.sizes
    if args.seeds is not None: seeds = args.seeds
    if args.steps is not None: steps = args.steps
    q = mixing_matrix(k, seed=args.mix_seed)
    out_path = args.out or os.path.join(os.path.dirname(__file__), '..', 'results', f'mixed_{args.mode}_v03.json')
    rows = []; t0 = time.time()
    for name in names:
        for seed in seeds:
            for n_train in sizes:
                n_test = 12 if k == 2 else 260
                train_data, test_data = make_split(k, q, seed=123 + seed, n_train=n_train, n_test=n_test)
                model, weights = make_model(name, k, q, seed)
                start = time.time()
                train(model, weights, train_data, steps, seed, lr=3e-3)
                metrics = evaluate(model, test_data, q)
                row = dict(model=name, seed=seed, n_train=n_train, steps=steps,
                           params=count_params(model), train_time_s=round(time.time() - start, 3), **metrics)
                if hasattr(model, 'cell'):
                    probes = probe_slots(model, train_data, test_data, k)
                    row.update(probes)
                    if weights.get('obs', 1.0) == 0.0:
                        probe_metrics = readout_probe(model, train_data, test_data, k)
                        row.update(probe_metrics)
                        row['all_exact'] = probe_metrics['readout_all_exact']
                        row['per_factor'] = probe_metrics['readout_per_factor']
                        row['protocol'] = 'pure JEPA: latent prediction only; post-hoc ridge readout from z_hat'
                    else:
                        row['protocol'] = 'next mixed observation prediction (obs loss enabled)'
                    gates = np.asarray(metrics['action_group_norms'])
                    assignment = probes['assignment']
                    row['gate_selectivity'] = float(np.mean([gates[i, assignment[i]] / max(gates[i].sum(), 1e-12) for i in range(k)]))
                rows.append(row)
                extra = f" probe={row.get('specificity', float('nan')):.2f} gates={row.get('gate_selectivity', float('nan')):.2f}"
                print(f"{name:22s} seed={seed} N={n_train:3d} exact={row['all_exact']:.3f} "
                      f"mse={row['obs_mse']:.4f}{extra}", flush=True)
    payload = dict(config=dict(mode=args.mode, k=k, sizes=sizes, seeds=seeds, steps=steps,
                               mix_seed=args.mix_seed, mix_matrix=q.tolist(),
                               observation='x = one_hot(state).flatten() @ Q.T; Q orthogonal',
                               supervision='next mixed observation MSE; no factor labels in loss',
                               local_support='Every local (state_i, action_i) pair occurs in each training split',
                               models={name: count_params(make_model(name, k, q, 0)[0]) for name in names}), rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print('saved', os.path.abspath(out_path), 'elapsed_s', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
