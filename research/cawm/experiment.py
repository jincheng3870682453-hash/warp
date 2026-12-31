"""
CAWM MVP benchmark: synthetic modular causal world, factorized vector observations.

Environment: K=4 independent factors, each s_i in {0,1,2}, binary action a_i in {0,1}.
Each factor has its own hidden local transition rule. Random (s, a) pairs are sampled;
a fixed 20% set of global combinations is held out for compositional-generalization tests.

Models compared under matched parameter / step budgets:
  - TransformerWM : factor tokens + self-attention + per-factor head ("brute-force" baseline)
  - DenseMLPWM    : concatenated (s, a) -> MLP -> next-state logits
  - CAWM          : shared encoder -> slots; EMA target encoder; per-slot predictors with
                    all actions as inputs + action-column group Lasso; JEPA latent loss;
                    VICReg anti-collapse; shared decoder for supervised next-state logits.
"""
import argparse, copy, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 4
N_STATE = 3

# K distinct local transition rules on ternary state, binary action.
# (Checked pairwise distinct on all 6 local (s,a) inputs.)
RULES = [
    lambda s, a: (s + a) % 3,          # 0: increment
    lambda s, a: (s - a) % 3,          # 1: decrement
    lambda s, a: (2 * s + a) % 3,      # 2: double + action
    lambda s, a: (s + 2 * a + 1) % 3,  # 3: increment + shift (different from rule 0 on a=0)
    lambda s, a: (2 - s + a) % 3,      # 4: reflect around 2 + action
    lambda s, a: (2 * s + 1 - a) % 3,  # 5: double + 1 - action
]
BASE_RULES = [0, 1, 2, 3]
ADAPT_RULES = [0, 1, 4, 3]  # factor 2 rule changes 2 -> 4


def build_all_pairs(rules):
    states = np.array(np.meshgrid(*[np.arange(N_STATE)] * K, indexing='ij')).reshape(K, -1).T  # (81,4)
    acts = np.array(np.meshgrid(*[np.arange(2)] * K, indexing='ij')).reshape(K, -1).T  # (16,4)
    S = np.repeat(states, len(acts), axis=0)
    A = np.tile(acts, (len(states), 1))
    nxt = np.zeros_like(S)
    for i in range(K):
        nxt[:, i] = RULES[rules[i]](S[:, i], A[:, i])
    return S, A, nxt


def onehot_state(s):
    return F.one_hot(torch.as_tensor(s, dtype=torch.long), N_STATE).float()


class SplitData:
    def __init__(self, rules, seed=0, n_train=128, n_test=260):
        self._rules = rules
        S, A, Y = build_all_pairs(rules)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(S))
        self.test_idx = perm[:n_test]
        self.pool = perm[n_test:]
        self.test = self._pack(S, A, Y, self.test_idx)
        self.train_idx = rng.choice(self.pool, size=n_train, replace=False)
        self.train = self._pack(S, A, Y, self.train_idx)

    def _pack(self, S, A, Y, idx):
        return {
            'x': onehot_state(S[idx]),                       # (N,K,3)
            'a': torch.as_tensor(A[idx], dtype=torch.float32),  # (N,K)
            'y': torch.as_tensor(Y[idx], dtype=torch.long),     # (N,K)
        }

    def resample(self, n_train, rng):
        self.train_idx = rng.choice(self.pool, size=n_train, replace=False)
        S, A, Y = build_all_pairs(self._rules)
        return self._pack(S, A, Y, self.train_idx)


class DenseMLPWM(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        in_dim = K * (N_STATE + 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, K * N_STATE),
        )

    def forward(self, x, a, x_next=None):
        z = torch.cat([x.reshape(x.shape[0], -1), a], dim=-1)
        return self.net(z).reshape(-1, K, N_STATE), {}


class TransformerWM(nn.Module):
    def __init__(self, d_model=28, nhead=4, layers=1, dim_ff=56):
        super().__init__()
        self.inp = nn.Linear(N_STATE + 1, d_model)
        self.pos = nn.Parameter(torch.randn(1, K, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                                           dropout=0.0, batch_first=True, activation='gelu', norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, N_STATE)

    def forward(self, x, a, x_next=None):
        tok = torch.cat([x, a.unsqueeze(-1)], dim=-1)  # (B,K,4)
        h = self.enc(self.inp(tok) + self.pos)
        return self.head(h), {}


class SlotPredictor(nn.Module):
    def __init__(self, latent_dim, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + K, hidden), nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z_i, a):
        return self.net(torch.cat([z_i, a], dim=-1))

    def action_group_norms(self):
        W = self.net[0].weight  # (hidden, latent+K)
        cols = W[:, -K:]  # one column per action dim
        return cols.norm(dim=0)


class CAWM(nn.Module):
    def __init__(self, latent_dim=16, hidden=32, ema=0.99):
        super().__init__()
        self.latent_dim = latent_dim
        self.ema = ema
        self.encoder = nn.Sequential(
            nn.Linear(N_STATE, hidden), nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictors = nn.ModuleList([SlotPredictor(latent_dim, hidden) for _ in range(K)])
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.GELU(),
            nn.Linear(hidden, N_STATE),
        )

    def encode(self, x, target=False):
        B, Kk, _ = x.shape
        enc = self.target_encoder if target else self.encoder
        return enc(x.reshape(B * Kk, -1)).reshape(B, Kk, self.latent_dim)

    @torch.no_grad()
    def ema_update(self):
        for p, q in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            q.mul_(self.ema).add_(p, alpha=1 - self.ema)

    def forward(self, x, a, x_next=None):
        z = self.encode(x)  # (B,K,L)
        preds = torch.stack([self.predictors[i](z[:, i], a) for i in range(K)], dim=1)
        logits = self.decoder(preds)
        aux = {'z': z, 'preds': preds}
        if x_next is not None:
            with torch.no_grad():
                aux['z_next'] = self.encode(x_next, target=True)
        return logits, aux


def vicreg_loss(z, eps=1e-4):
    """z: (B, ...) -> flatten non-batch dims; variance + covariance terms."""
    z = z.reshape(z.shape[0], -1)
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(1, z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off ** 2).mean()
    return var_loss + cov_loss


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_model(name, seed):
    torch.manual_seed(seed)
    if name == 'transformer':
        return TransformerWM(), 1e-3
    if name == 'mlp':
        return DenseMLPWM(), 1e-3
    if name == 'cawm':
        return CAWM(), 1e-3
    raise ValueError(name)


def train_steps(model, name, train, steps, seed=0, batch_size=64, lr=1e-3, log_every=0):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    N = len(train['x'])
    bs = min(batch_size, N)
    model.train()
    for step in range(steps):
        idx = rng.choice(N, size=bs, replace=False)
        x, a, y = train['x'][idx], train['a'][idx], train['y'][idx]
        x_next = onehot_state(y)
        opt.zero_grad()
        logits, aux = model(x, a, x_next=x_next)
        ce = F.cross_entropy(logits.reshape(-1, N_STATE), y.reshape(-1))
        if name == 'cawm':
            preds, z_next = aux['preds'], aux['z_next']
            jepa = F.mse_loss(preds, z_next)
            vic = vicreg_loss(aux['z'])
            sp = sum(p.action_group_norms().sum() for p in model.predictors)
            loss = ce + 0.5 * jepa + 0.05 * vic + 2e-3 * sp
        else:
            loss = ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if name == 'cawm':
            model.ema_update()
        if log_every and (step + 1) % log_every == 0:
            print(f'  step {step+1}: loss {loss.item():.4f} ce {ce.item():.4f}', flush=True)
    return model


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    logits, aux = model(data['x'], data['a'])
    pred = logits.argmax(-1)  # (N,K)
    per_factor = (pred == data['y']).float().mean(dim=0).tolist()
    all_exact = (pred == data['y']).all(dim=1).float().mean().item()
    unchanged_idx = [0, 1, 3]
    unchanged_exact = (pred[:, unchanged_idx] == data['y'][:, unchanged_idx]).all(dim=1).float().mean().item()
    out = {'per_factor': per_factor, 'all_exact': all_exact, 'unchanged_exact': unchanged_exact}
    if 'z' in aux:
        z = aux['z'].reshape(aux['z'].shape[0], -1)
        z = z - z.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(z)
        p = sv / sv.sum()
        eff_rank = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
        out['latent_eff_rank'] = eff_rank
        out['latent_std'] = float(z.std(dim=0).mean().item())
        out['action_group_norms'] = [p.action_group_norms().detach().tolist() for p in model.predictors]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='quick', choices=['quick', 'full'])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'results', 'cawm', 'legacy', 'results.json'))
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    print('params:', {n: count_params(make_model(n, 0)[0]) for n in ['cawm', 'transformer', 'mlp']})

    data = SplitData(BASE_RULES, seed=123, n_train=256)
    if args.mode == 'quick':
        seeds = [0]
        sizes = [32, 64, 128, 256]
        steps = 500
        adapt_steps = 160
    else:
        seeds = [0, 1, 2]
        sizes = [32, 64, 128, 256]
        steps = 1200
        adapt_steps = 160

    results = {'config': {'K': K, 'base_rules': BASE_RULES, 'adapt_rules': ADAPT_RULES,
                          'sizes': sizes, 'seeds': seeds, 'steps': steps,
                          'adapt_steps': adapt_steps, 'mode': args.mode,
                          'params': {n: count_params(make_model(n, 0)[0]) for n in ['cawm', 'transformer', 'mlp']}},
               'sample_efficiency': [], 'adaptation': []}

    models = ['cawm', 'transformer', 'mlp']
    for name in models:
        for seed in seeds:
            for n_train in sizes:
                d = SplitData(BASE_RULES, seed=123 + seed, n_train=n_train)
                model, lr = make_model(name, seed)
                t = time.time()
                train_steps(model, name, d.train, steps, seed=seed, lr=lr)
                ev = evaluate(model, d.test)
                row = {'model': name, 'seed': seed, 'n_train': n_train, 'steps': steps,
                       'train_time_s': round(time.time() - t, 2), **ev}
                results['sample_efficiency'].append(row)
                print(f"[eff] {name:11s} seed={seed} N={n_train:3d} exact={ev['all_exact']:.3f} "
                      f"per_factor={[round(v,2) for v in ev['per_factor']]} t={row['train_time_s']}s", flush=True)
        # adaptation runs
        for seed in seeds:
            base = SplitData(BASE_RULES, seed=123 + seed, n_train=256)
            adapt = SplitData(ADAPT_RULES, seed=123 + seed, n_train=256)
            model, lr = make_model(name, seed)
            train_steps(model, name, base.train, steps, seed=seed, lr=lr)
            before = evaluate(model, adapt.test)
            row_base = {'model': name, 'seed': seed, 'phase': 'before', 'step': 0, **before}
            results['adaptation'].append(row_base)
            # fine-tune on 32 new-rule samples; evaluate at checkpoints
            new_train = adapt.resample(32, np.random.default_rng(321 + seed))
            checkpoints = sorted(set([0, 5, 10, 20, 40, adapt_steps]))
            done = 0
            for cp in checkpoints[1:]:
                train_steps(model, name, new_train, cp - done, seed=1000 + seed + cp, lr=lr)
                done = cp
                ev = evaluate(model, adapt.test)
                row = {'model': name, 'seed': seed, 'phase': 'adapt', 'step': cp, **ev}
                results['adaptation'].append(row)
            print(f"[adapt] {name:11s} seed={seed} before changed={before['per_factor'][2]:.2f} "
                  f"after(cp={adapt_steps}) changed={ev['per_factor'][2]:.2f} "
                  f"unchanged_exact={ev['unchanged_exact']:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print('saved', args.out, 'elapsed', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
