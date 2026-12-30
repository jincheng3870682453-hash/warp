"""Minimal kill-tests for sparse fast memory and cross-background dynamic equivalence.

Memory math (single real transition, no gradient through the fast matrix):
    r = y - (S0 + F)^T k
    u = k - Q^T (Q Q^T + eps I)^-1 Q k
    F <- F + eta * u r^T / (k^T u + eps)
Q contains only recently active keys that must be protected. Keys themselves are never
forced to be globally orthogonal. Mental rollouts call read/predict without write.

Background math:
    x_t^v = Q_mix [c(s_t), b_t^v],  s_{t+1} = f(s_t, a_t)
    L = L_JEPA(x_t^A, a, x_{t+1}^A) + L_JEPA(x_t^B, a, x_{t+1}^B)
        + lambda ||E(x_t^A) - E(x_t^B)||^2
The two views share s and a but have independent backgrounds. This supplies the signal
that distinguishes action-relevant state from a predictable private background.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sparse_topk(logits, k=4, temperature=0.1):
    """L1-normalized sparse address; gradients flow to the selected entries only."""
    if k >= logits.shape[-1]:
        return torch.softmax(logits / temperature, dim=-1)
    vals, idx = torch.topk(logits, k=k, dim=-1)
    weights = torch.softmax(vals / temperature, dim=-1)
    out = torch.zeros_like(logits)
    return out.scatter(-1, idx, weights)


class SparseFastMemory(nn.Module):
    """A slow matrix plus a runtime fast matrix with protected residual writes."""

    def __init__(self, slots, out_dim):
        super().__init__()
        self.slow = nn.Parameter(torch.zeros(slots, out_dim))
        self.register_buffer("fast", torch.zeros(slots, out_dim))

    def read(self, key, include_fast=True):
        weight = self.slow + self.fast if include_fast else self.slow
        return key @ weight

    @torch.no_grad()
    def write(self, key, target, protected=None, eta=1.0, ridge=1e-8):
        """Write one real observation. Returns diagnostics, never writes during read."""
        if key.ndim != 1 or target.ndim != 1:
            raise ValueError("Runtime write expects one key and one target")
        residual = target - self.read(key)
        write_key = key
        if protected is not None and len(protected):
            q = protected.reshape(len(protected), -1)
            gram = q @ q.T
            coeff = torch.linalg.solve(
                gram + ridge * torch.eye(len(q), device=q.device, dtype=q.dtype),
                q @ key,
            )
            write_key = key - q.T @ coeff
        denom = torch.dot(key, write_key)
        if float(denom) <= 1e-8:
            return dict(written=False, residual_norm=float(residual.norm()), denom=float(denom))
        self.fast.add_(eta * torch.outer(write_key, residual) / denom)
        return dict(written=True, residual_norm=float(residual.norm()), denom=float(denom))

    @torch.no_grad()
    def reset_fast(self):
        self.fast.zero_()


def run_memory_kill_test():
    """Check smooth sharing, exact local protection, and zero writes on rollout."""
    dev = "cpu"
    dtype = torch.float64
    near = torch.tensor([0.4, 0.6, 0.0], dtype=dtype, device=dev)
    far = torch.tensor([0.0, 0.4, 0.6], dtype=dtype, device=dev)
    anchor = torch.tensor([0.6, 0.4, 0.0], dtype=dtype, device=dev)
    y0 = torch.tensor([1.0, -0.5], dtype=dtype, device=dev)
    y1 = torch.tensor([0.0, 1.0], dtype=dtype, device=dev)

    mem = SparseFastMemory(3, 2).to(dtype)
    mem.write(anchor, y0)
    soft_near_error = float((mem.read(near) - y0).norm())
    hard_key = torch.zeros_like(near)
    hard_key[int(near.argmax())] = 1.0
    hard_near_error = float((mem.read(hard_key) - y0).norm())

    before = mem.read(anchor).detach().clone()
    mem.write(far, y1, protected=anchor[None, :])
    protected_error = float((mem.read(anchor) - before).abs().max())
    protected_new_error = float((mem.read(far) - y1).abs().max())

    mem_naive = SparseFastMemory(3, 2).to(dtype)
    mem_naive.write(anchor, y0)
    before_naive = mem_naive.read(anchor).detach().clone()
    mem_naive.write(far, y1)
    naive_interference = float((mem_naive.read(anchor) - before_naive).abs().max())

    fast_before = mem.fast.detach().clone()
    rollout = mem.read(near)
    for _ in range(8):
        rollout = mem.read(torch.softmax(rollout, dim=-1).to(dtype))
    rollout_write_delta = float((mem.fast - fast_before).abs().max())
    mem.reset_fast()
    reset_norm = float(mem.fast.abs().max())

    cosine = float(F.cosine_similarity(anchor, near, dim=0))
    result = dict(
        similar_key_cosine=round(cosine, 6),
        soft_near_error=round(soft_near_error, 8),
        hard_near_error=round(hard_near_error, 8),
        naive_interference=round(naive_interference, 8),
        protected_interference=round(protected_error, 10),
        protected_new_error=round(protected_new_error, 10),
        rollout_write_delta=round(rollout_write_delta, 10),
        reset_norm=round(reset_norm, 10),
    )
    result["pass"] = bool(
        soft_near_error < 0.2 * hard_near_error
        and naive_interference > 1e-3
        and protected_error < 1e-7
        and protected_new_error < 1e-7
        and rollout_write_delta == 0.0
        and reset_norm == 0.0
    )
    return result


class LinearEncoder(nn.Module):
    def __init__(self, obs_dim, latent_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(obs_dim, latent_dim) / np.sqrt(obs_dim))
        self.bias = nn.Parameter(torch.zeros(latent_dim))

    def forward(self, x):
        return x @ self.weight + self.bias


class NearIdentityActionPredictor(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.base = nn.Parameter(torch.eye(latent_dim))
        self.effect = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        self.offset = nn.Parameter(torch.zeros(latent_dim))

    def forward(self, z, a):
        return z @ self.base.T + a[:, None] * (z @ self.effect.T + self.offset)


class TinyJEPA(nn.Module):
    def __init__(self, obs_dim, latent_dim=4, ema=0.99):
        super().__init__()
        self.enc = LinearEncoder(obs_dim, latent_dim)
        self.target_enc = copy.deepcopy(self.enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        self.pred = NearIdentityActionPredictor(latent_dim)
        self.ema = ema

    @torch.no_grad()
    def ema_update(self):
        for p, tp in zip(self.enc.parameters(), self.target_enc.parameters()):
            tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


class BackgroundWorld:
    def __init__(self, seed=991, state_dim=3, bg_dim=6, bg_scale=2.0, device="cpu"):
        rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.bg_dim = bg_dim
        self.obs_dim = state_dim + bg_dim
        self.device = device
        self.bg_scale = bg_scale
        q = np.linalg.qr(rng.normal(size=(self.obs_dim, self.obs_dim)))[0]
        self.q = torch.as_tensor(q, dtype=torch.float32, device=device)
        self.registered = None

    def observe(self, state, bg):
        state_oh = F.one_hot(state, self.state_dim).float() - 1.0 / self.state_dim
        raw = torch.cat([state_oh, self.bg_scale * bg], dim=-1)
        return raw @ self.q.T

    def sample(self, batch, rng, paired=False):
        state = torch.randint(0, self.state_dim, (batch,), device=self.device)
        action = torch.randint(0, 2, (batch,), device=self.device).float()
        next_state = (state + action.long()) % self.state_dim

        def one_view():
            bg = torch.as_tensor(
                rng.normal(size=(batch, self.bg_dim)), dtype=torch.float32, device=self.device
            )
            # A smooth, fully predictable nuisance: the action never changes it.
            next_bg = 0.98 * bg
            return self.observe(state, bg), self.observe(next_state, next_bg), bg

        xa, xan, bga = one_view()
        if not paired:
            return xa, action, xan, state, next_state, bga
        xb, xbn, bgb = one_view()
        return (xa, xan, bga), (xb, xbn, bgb), action, state, next_state


def ridge_fit(x, y, lam=1e-5):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xa = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    return np.linalg.solve(xa.T @ xa + lam * np.eye(xa.shape[1]), xa.T @ y)


def ridge_predict(x, w):
    return np.concatenate([x, np.ones((len(x), 1))], axis=1) @ w


def r2_score(y, pred):
    return float(1.0 - ((y - pred) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12))


@torch.no_grad()
def eval_background_model(model, world, seed=12345, n=4096):
    rng = np.random.default_rng(seed)
    xa, action, xan, state, next_state, bg = world.sample(n, rng)
    z = model.enc(xa)
    zh = model.pred(z, action)
    zt = model.target_enc(xan)
    split = n // 2
    zn = z.cpu().numpy()
    zhn = zh.cpu().numpy()
    state_np = state.cpu().numpy()
    next_np = next_state.cpu().numpy()
    bg_np = bg.cpu().numpy()
    oh = np.eye(world.state_dim)
    state_w = ridge_fit(zn[:split], oh[state_np[:split]])
    next_w = ridge_fit(zhn[:split], oh[next_np[:split]])
    bg_w = ridge_fit(zn[:split], bg_np[:split])
    state_logits = ridge_predict(zn[split:], state_w)
    next_logits = ridge_predict(zhn[split:], next_w)
    bg_pred = ridge_predict(zn[split:], bg_w)

    # Same state and action, fresh independent backgrounds: measures direct nuisance sensitivity.
    vb = world.sample(n, rng, paired=True)
    (va, _, _), (vb_view, _, _), _, _, _ = vb
    equiv_mse = float(F.mse_loss(model.enc(va), model.enc(vb_view)))
    latent_var = float(z.var(dim=0).mean())
    return dict(
        state_acc=round(float((state_logits.argmax(-1) == state_np[split:]).mean()), 4),
        next_state_acc=round(float((next_logits.argmax(-1) == next_np[split:]).mean()), 4),
        bg_r2=round(r2_score(bg_np[split:], bg_pred), 4),
        equiv_mse=round(equiv_mse, 6),
        equiv_relative=round(equiv_mse / max(2.0 * latent_var, 1e-12), 6),
        latent_var=round(latent_var, 6),
        pred_mse=round(float(F.mse_loss(zh, zt)), 6),
    )


def train_background_job(seed=0, equiv_weight=0.0, steps=2500, bg_scale=2.0, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    world = BackgroundWorld(seed=991, bg_scale=bg_scale, device=device)
    model = TinyJEPA(world.obs_dim, latent_dim=4, ema=0.99).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    batch = 128
    for step in range(steps):
        views = world.sample(batch, rng, paired=True)
        (xa, xan, _), (xb, xbn, _), action, _, _ = views
        za, zb = model.enc(xa), model.enc(xb)
        with torch.no_grad():
            ta, tb = model.target_enc(xan), model.target_enc(xbn)
        pred_loss = 0.5 * (
            F.mse_loss(model.pred(za, action), ta) + F.mse_loss(model.pred(zb, action), tb)
        )
        equiv_loss = F.mse_loss(za, zb)
        loss = pred_loss + equiv_weight * equiv_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.ema_update()
    metrics = eval_background_model(model, world, seed=7777 + seed)
    return dict(seed=seed, equiv_weight=equiv_weight, steps=steps, bg_scale=bg_scale, **metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["memory", "bg_smoke", "all"], default="all")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/first_principles/sparse_equivalence_smoke.json")
    args = ap.parse_args()
    started = time.time()
    result = {}
    if args.stage in ("memory", "all"):
        result["memory"] = run_memory_kill_test()
        print("memory", json.dumps(result["memory"]), flush=True)
    if args.stage in ("bg_smoke", "all"):
        rows = []
        for weight in [0.0, 1.0, 10.0]:
            row = train_background_job(
                seed=0, equiv_weight=weight, steps=args.steps, device=args.device
            )
            rows.append(row)
            print("background", json.dumps(row), flush=True)
        result["background"] = rows
    result["wall_s"] = round(time.time() - started, 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
