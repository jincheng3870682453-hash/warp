"""
WARP — Whitened Action-gated Residual Predictor.

One tiny cell: predicts the NEXT CONTROLLABLE LATENT CHANGE.

    z_hat_{t+1, i} = z_{t, i} + phi_i( [z_{t, i} ; a_t] )

- residual update: learn what changes, not the whole state
- action-gated: the first-layer action columns get a group-Lasso penalty,
  so each slot only listens to a few action dimensions (learned, not hard-coded)
- whitened: caller adds VICReg-style Cov(z) ≈ I loss to prevent collapse

That's the whole idea. This module is the minimal runnable unit.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WARP(nn.Module):
    """K per-slot residual predictors. One cell, one formula."""

    def __init__(self, num_slots, latent_dim, num_actions, hidden=24):
        super().__init__()
        self.num_slots = num_slots
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        self.predictors = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(latent_dim + num_actions, hidden), nn.GELU(),
                nn.Linear(hidden, latent_dim),
            ) for _ in range(num_slots)]
        )
        # Start from identity transition (delta = 0): stable residual initialization.
        for p in self.predictors:
            nn.init.zeros_(p[-1].weight)
            nn.init.zeros_(p[-1].bias)

    def forward(self, z, a):
        """z: (B,K,L), a: (B,A) -> z_hat_next: (B,K,L)"""
        if a.dim() == 2 and self.num_actions == z.shape[1]:
            pass
        outs = []
        for i, p in enumerate(self.predictors):
            inp = torch.cat([z[:, i], a], dim=-1)
            outs.append(z[:, i] + p(inp))
        return torch.stack(outs, dim=1)

    def action_column_norms(self):
        """(K slots, A actions) group norms of first-layer action columns."""
        ns = []
        for p in self.predictors:
            w = p[0].weight[:, self.latent_dim:]  # (hidden, A)
            ns.append(w.norm(dim=0))
        return torch.stack(ns, dim=0)

    def group_lasso(self):
        return self.action_column_norms().sum()


class BilinearActionCell(nn.Module):
    """Bilinear WARP cell for linearly mixed discrete observations.

        z'_i = A_i z_i + sum_j a_j B_ij z_i

    A_i is the action-independent local transition. Each B_ij is the effect of
    action j on slot i; a group-Lasso penalty on whole matrices learns which
    action affects which slot. At initialization every A_i is identity and every
    B_ij is zero. With ``action_bias=True`` an optional per-(slot, action) offset
    vector c_ij is added inside the action-weighted sum (initialized to zero),
    absorbing constant shifts not explained by z_i alone.
    """

    def __init__(self, num_slots, latent_dim, num_actions=None, action_bias=False):
        super().__init__()
        self.num_slots = num_slots
        self.latent_dim = latent_dim
        self.num_actions = num_slots if num_actions is None else num_actions
        self.action_bias = action_bias
        self.base = nn.ParameterList([
            nn.Parameter(torch.eye(latent_dim)) for _ in range(num_slots)
        ])
        self.effects = nn.ParameterList([
            nn.Parameter(torch.zeros(self.num_actions, latent_dim, latent_dim))
            for _ in range(num_slots)
        ])
        if self.action_bias:
            self.offsets = nn.ParameterList([
                nn.Parameter(torch.zeros(self.num_actions, latent_dim))
                for _ in range(num_slots)
            ])

    def forward(self, z, a):
        """z: (B,K,L), a: (B,A) -> z_hat_next: (B,K,L)."""
        outs = []
        for i in range(self.num_slots):
            base = z[:, i] @ self.base[i].T
            per_action = torch.einsum('bd,acd->bac', z[:, i], self.effects[i])
            if self.action_bias:
                per_action = per_action + self.offsets[i].unsqueeze(0)
            outs.append(base + (per_action * a.unsqueeze(-1)).sum(dim=1))
        return torch.stack(outs, dim=1)

    def action_column_norms(self):
        """(K slots, A actions): Frobenius norm of every action-effect matrix."""
        norms = []
        for i in range(self.num_slots):
            n = self.effects[i].norm(dim=(1, 2))
            if self.action_bias:
                n = n + self.offsets[i].norm(dim=-1)
            norms.append(n)
        return torch.stack(norms, dim=0)

    def group_lasso(self):
        return self.action_column_norms().sum()


def vicreg_loss(z, eps=1e-4):
    """Variance + covariance anti-collapse on latent features z (B, ...)."""
    z = z.reshape(z.shape[0], -1)
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(1, z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off ** 2).mean()
    return var_loss + cov_loss


def warp_loss(z_hat, z_target, z_current, cell, lambda_whiten=0.05, lambda_sparse=2e-3):
    """One-line training objective: predict next latent + whiten + sparse action edges."""
    pred = F.mse_loss(z_hat, z_target.detach())
    whiten = vicreg_loss(z_current)
    sparse = cell.group_lasso()
    return pred + lambda_whiten * whiten + lambda_sparse * sparse, pred, whiten, sparse


def predictive_infonce(pred, target, tau=0.1, soft=True, kernel_tau=0.05):
    """Contrastive anti-collapse for JEPA without per-dimension variance floors.

    Unlike VICReg (relu(1 - std)) or SIGReg (match isotropic Gaussian), which force
    EVERY latent coordinate to carry unit variance / Gaussian statistics and can
    therefore fill redundant dimensions with unpredictable observation noise,
    this objective only requires predicted latents to retrieve their paired target
    latents among the batch. Gradients flow into ``pred`` only; ``target`` is detached.

    soft=True uses a label-free soft-positive kernel built from target self-similarity
    (relaxes false-negative pushing when batch items share latent factors); soft=False
    is standard symmetric instance InfoNCE.
    """
    a = F.normalize(pred.reshape(len(pred), -1), dim=-1)
    b = F.normalize(target.reshape(len(target), -1).detach(), dim=-1)
    logits = a @ b.T / tau
    if soft:
        with torch.no_grad():
            w = torch.softmax((b @ b.T) / kernel_tau, dim=1)
        loss_t = -(w * F.log_softmax(logits, 1)).sum(1).mean()
        loss_s = -(w * F.log_softmax(logits.T, 1)).sum(1).mean()
    else:
        labels = torch.arange(len(a), device=logits.device)
        loss_t = F.cross_entropy(logits, labels)
        loss_s = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_t + loss_s)
