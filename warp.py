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
