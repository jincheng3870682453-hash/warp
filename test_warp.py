"""
Minimal validation unit for WARP. Run:  python test_warp.py

Tiny world: K=2 ternary factors, 2 binary actions, different local rule per factor.
Total 36 (state, action) pairs; hold out 12 never-seen global combinations.
Train on only 16 pairs. No attention, no Transformer, no next-token softmax over a corpus.
"""
import copy, random, unittest
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from warp import WARP, vicreg_loss

K = 2
N_STATE = 3
RULES = [
    lambda s, a: (s + a) % 3,  # factor 0: increment
    lambda s, a: (s - a) % 3,  # factor 1: decrement
]


def make_world(seed=3, n_train=16, n_test=12):
    states = np.array([[s0, s1] for s0 in range(3) for s1 in range(3)], dtype=np.int64)
    acts = np.array([[a0, a1] for a0 in range(2) for a1 in range(2)], dtype=np.int64)
    S = np.repeat(states, len(acts), axis=0)
    A = np.tile(acts, (len(states), 1))
    Y = np.zeros_like(S)
    for i in range(K):
        Y[:, i] = RULES[i](S[:, i], A[:, i])
    rng = np.random.default_rng(seed)
    # pick a deterministic split whose train set covers every local (s_i, a_i) pair for both factors
    for attempt in range(200):
        perm = rng.permutation(len(S))
        test_idx, pool = perm[:n_test], perm[n_test:]
        tr = rng.choice(pool, size=n_train, replace=False)
        ok = all(set(zip(S[tr, i].tolist(), A[tr, i].tolist())) == {(s, a) for s in range(3) for a in range(2)} for i in range(K))
        if ok:
            break
    else:
        raise RuntimeError('could not find split')
    def pack(idx):
        return (F.one_hot(torch.as_tensor(S[idx]), N_STATE).float(),
                torch.as_tensor(A[idx], dtype=torch.float32),
                torch.as_tensor(Y[idx], dtype=torch.long))
    return pack(tr), pack(test_idx)


class TinyModel(nn.Module):
    def __init__(self, latent_dim=8, hidden=24, ema=0.99):
        super().__init__()
        self.ema = ema
        self.encoder = nn.Sequential(nn.Linear(N_STATE, 16), nn.GELU(), nn.Linear(16, latent_dim))
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.warp = WARP(K, latent_dim, K, hidden)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 16), nn.GELU(), nn.Linear(16, N_STATE))

    def encode(self, x, target=False):
        enc = self.target_encoder if target else self.encoder
        return enc(x.reshape(x.shape[0] * K, -1)).reshape(x.shape[0], K, -1)

    @torch.no_grad()
    def ema_update(self):
        for p, q in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            q.mul_(self.ema).add_(p, alpha=1 - self.ema)

    def forward(self, x, a, x_next):
        z = self.encode(x)
        with torch.no_grad():
            z_next = self.encode(x_next, target=True)
        z_hat = self.warp(z, a)
        logits = self.decoder(z_hat)
        return logits, z, z_hat, z_next


def train_tiny(seed=0, steps=500):
    torch.manual_seed(seed)
    (x, a, y), (xt, at, yt) = make_world()
    model = TinyModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    for step in range(steps):
        x_next = F.one_hot(y, N_STATE).float()
        logits, z, z_hat, z_next = model(x, a, x_next)
        ce = F.cross_entropy(logits.reshape(-1, N_STATE), y.reshape(-1))
        jepa = F.mse_loss(z_hat, z_next)
        loss = ce + 0.5 * jepa + 0.05 * vicreg_loss(z) + 2e-3 * model.warp.group_lasso()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); model.ema_update()
    with torch.no_grad():
        logits, z, z_hat, _ = model(xt, at, torch.nn.functional.one_hot(yt, N_STATE).float())
        pred = logits.argmax(-1)
        exact = (pred == yt).all(dim=1).float().mean().item()
        per_factor = (pred == yt).float().mean(dim=0).tolist()
        zf = z.reshape(z.shape[0], -1); zf = zf - zf.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(zf); p = sv / sv.sum()
        eff_rank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
        std = float(zf.std(0).mean())
        gates = model.warp.action_column_norms().detach()
    return {'exact': exact, 'per_factor': per_factor, 'eff_rank': eff_rank, 'std': std, 'gates': gates, 'model': model}


class TestWARP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = train_tiny(seed=0, steps=500)

    def test_01_shapes_and_residual_init(self):
        torch.manual_seed(0)
        cell = WARP(K, 8, K)
        z = torch.randn(4, K, 8); a = torch.randint(0, 2, (4, K)).float()
        out = cell(z, a)
        self.assertEqual(tuple(out.shape), (4, K, 8))
        # zero-initialized last layer => initial cell is exact identity (predict delta=0)
        self.assertTrue(torch.allclose(out, z, atol=1e-6))

    def test_02_never_seen_combinations(self):
        self.assertGreaterEqual(self.out['exact'], 0.95, f"held-out exact {self.out['exact']}")
        self.assertTrue(all(v >= 0.95 for v in self.out['per_factor']), self.out['per_factor'])

    def test_03_no_collapse(self):
        self.assertGreater(self.out['eff_rank'], 2.5, f"effective rank {self.out['eff_rank']}")
        self.assertGreater(self.out['std'], 0.5)

    def test_04_sparse_action_edges_learned(self):
        g = self.out['gates']  # (K slots, K actions)
        for i in range(K):
            own = g[i, i].item(); others = [g[i, j].item() for j in range(K) if j != i]
            self.assertGreater(own, 3 * max(others), f"slot {i} gates {g.tolist()}")


if __name__ == '__main__':
    out = train_tiny(seed=0, steps=500)
    print(f"held-out exact: {out['exact']:.3f}  per-factor: {out['per_factor']}")
    print(f"latent eff_rank: {out['eff_rank']:.2f}  std: {out['std']:.3f}")
    print("action->slot gate norms:\n", out['gates'].numpy().round(3))
    unittest.main(argv=['test_warp.py', '-v'], exit=False)
