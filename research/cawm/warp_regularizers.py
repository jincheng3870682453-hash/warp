"""Regularizers inspired by public JEPA codebases.

SIGReg: reimplementation (clean-room, compact) of the Sketch Isotropic Gaussian
Regularizer described in the public zju3dv/SADL repository (MIT License,
Copyright (c) 2026 Junhan Sun, Hao Zhao, and Guofeng Zhang) and used by LeWM /
INTACT. It matches one-dimensional random projections of the batch embeddings
to an isotropic standard Gaussian via the Epps-Pulley characteristic-function
statistic. This file is an independent reimplementation for research testing.
"""
import math
import torch


def sigreg_loss(z, num_proj=256, knots=17):
    """Epps-Pulley / SIGReg on z with shape (B, ...) -> scalar."""
    z = z.reshape(z.shape[0], -1).float()
    b, d = z.shape
    # random unit projection directions
    dirs = torch.randn(d, num_proj, device=z.device, dtype=torch.float32)
    dirs = dirs / dirs.norm(p=2, dim=0).clamp_min(1e-8)
    if not hasattr(sigreg_loss, '_cache') or sigreg_loss._cache[0] != knots or sigreg_loss._cache[1] != z.device:
        t = torch.linspace(0, 3, knots, device=z.device, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, device=z.device, dtype=torch.float32)
        weights[0] = dt; weights[-1] = dt
        phi = torch.exp(-t.square() / 2)
        sigreg_loss._cache = (knots, z.device, t, phi, weights)
    _, _, t, phi, weights = sigreg_loss._cache
    proj = z @ dirs  # (B, K)
    x_t = proj.unsqueeze(-1) * t  # (B, K, Q)
    # characteristic function empirical mean over batch
    err = (x_t.cos().mean(0) - phi).square() + x_t.sin().mean(0).square()  # (K,Q)
    statistic = (err @ weights) * b
    return statistic.mean()


def canonical_capacity_fraction(h, z_target, ridge=1e-3, snr=9.0, eps=1e-6):
    """Finite-SNR canonical capacity of aligned (h -> z) channel, inspired by SADL.

    h: (B,Dh) encoder features (grad flows); z_target: (B,Dz) detached projected latents.
    Returns fraction in [0,1]; higher means h retains more of z's modes.
    """
    h = h.reshape(h.shape[0], -1).float()
    z = z_target.reshape(z_target.shape[0], -1).detach().float()
    h = h - h.mean(0, keepdim=True); z = z - z.mean(0, keepdim=True)
    n = float(h.shape[0])
    ch = h.T @ h / n; cz = z.T @ z / n; chz = h.T @ z / n
    sh = ch.diagonal().mean().clamp_min(eps); sz = cz.diagonal().mean().clamp_min(eps)
    lh = torch.linalg.cholesky(ch + ridge * sh * torch.eye(h.shape[1], device=h.device))
    lz = torch.linalg.cholesky(cz + ridge * sz * torch.eye(z.shape[1], device=z.device))
    left = torch.linalg.solve_triangular(lh, chz, upper=False)
    canonical = torch.linalg.solve_triangular(lz, left.T, upper=False).T
    gram = canonical @ canonical.T if canonical.shape[0] <= canonical.shape[1] else canonical.T @ canonical
    r = gram.shape[0]
    sign, logdet = torch.linalg.slogdet(torch.eye(r, device=gram.device) + snr * gram)
    return (logdet / (r * math.log1p(snr))).clamp(0.0, 1.0)


def sadl_mincut_penalty(h, z):
    """Toy SADL-style one-sided bridge: penalize if encoder channel capacity < projected capacity.

    This is only the capacity-matching idea applied to a single encoder/projected pair,
    not the full official SADL implementation with demand regularizers.
    """
    q_ch = canonical_capacity_fraction(h, z.detach())
    with torch.no_grad():
        q_out = canonical_capacity_fraction(z, z)
    return torch.relu(q_out.detach() - q_ch).square()
