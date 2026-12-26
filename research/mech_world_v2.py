"""World v2: carrier-modulated hidden discrete modes + strong smooth background.

Hidden mode m_t in {0..K-1} persists over tens of frames, but its additive signal is
multiplied by an oscillating carrier cos(phi_t) with non-stationary phase and jitter.
A single frame therefore contains signal * cos(phi_t); linear readout of m_t from a
single frame or short window is strongly attenuated, whereas phase-invariant envelope
energy (quadrature energy) recovers the mode amplitude regardless of carrier phase.
"""
import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))

_CACHE = {}


def build_am_world(device='cuda', beta=0.25, K=8, stay_prob=0.985, seed=4242,
                   n_frames=80000, carrier_omega=1.45, phase_jitter=0.45,
                   noise_std=0.12, dx=128):
    key = (beta, K, stay_prob, seed, n_frames, carrier_omega, phase_jitter, noise_std, dx, device)
    if key in _CACHE:
        return _CACHE[key]
    cache_dir = Path(os.environ.get('JEPA_CACHE_DIR', str(ROOT / '.cache')))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f'amworld_b{beta}_K{K}_p{stay_prob}_s{seed}_om{carrier_omega}_j{phase_jitter}.pt'
    cpath = cache_dir / tag
    if cpath.exists():
        d = torch.load(cpath, map_location=device, weights_only=False)
        _CACHE[key] = d
        return d

    g = torch.Generator(device='cpu').manual_seed(seed)
    t = torch.arange(n_frames, dtype=torch.float32)

    # Hidden Markov mode chain
    M = torch.zeros(n_frames, dtype=torch.long)
    cur = int(torch.randint(K, (1,), generator=g).item())
    for i in range(n_frames):
        if float(torch.rand((), generator=g).item()) > stay_prob:
            cur = int(torch.randint(K, (1,), generator=g).item())
        M[i] = cur

    # Non-stationary carrier phase with random-walk jitter and slow frequency drift
    drift = 0.22 * torch.sin(2 * torch.pi * t / 4300.0)
    dphi = carrier_omega + drift + phase_jitter * torch.randn(n_frames, generator=g)
    phi = torch.cumsum(dphi, dim=0)
    carrier = torch.cos(phi)  # [n_frames]

    # Mode code vectors (fixed random unit directions)
    U = torch.randn(K, dx, generator=g)
    U = U / U.norm(dim=1, keepdim=True)
    mode_sig = beta * U[M] * carrier.unsqueeze(1)  # [n_frames, dx]

    # Strong smooth multi-sine background (6 sinusoids, amplitude ~ 1 per channel)
    decoy = torch.zeros(n_frames, dx)
    for k in range(6):
        period = float(torch.empty(1).uniform_(40.0, 900.0, generator=g).item())
        wvec = torch.randn(dx, generator=g)
        wvec = wvec / wvec.norm() * (dx ** 0.5)
        ph0 = float(torch.empty(1).uniform_(0, 6.28, generator=g).item())
        decoy += torch.cos(2 * torch.pi * t / period + ph0).unsqueeze(1) * wvec.unsqueeze(0) * 0.55

    eps = noise_std * torch.randn(n_frames, dx, generator=g)
    spike_mask = (torch.rand(n_frames, 1, generator=g) < 0.015).float()
    spikes = spike_mask * torch.randn(n_frames, dx, generator=g) * 2.5

    # Orthogonal observation mixing so signal/background axes are entangled
    A = torch.randn(dx, dx, generator=g)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)

    clean_modal = mode_sig @ Q.T
    bg = (decoy + eps + spikes) @ Q.T
    X = (clean_modal + bg).contiguous().to(device)
    M_dev = M.to(device)
    # D target for R2_D: project background onto first 16 principal directions or raw decoy PC
    d_mat = bg.T @ bg / n_frames
    evals, evecs = torch.linalg.eigh(d_mat.to(device))
    D_latent = (bg.to(device) @ evecs[:, -8:].flip(1)).contiguous()  # top-8 bg principal comps

    d = dict(X=X, base_x=X, M=M_dev, D=D_latent, clean_modal=clean_modal.to(device), bg=bg.to(device))
    torch.save(d, cpath)
    _CACHE[key] = d
    return d


if __name__ == '__main__':
    # Calibrate raw linear observability of M from raw X (no training)
    for beta in [0.15, 0.25, 0.4]:
        w = build_am_world('cuda', beta=beta)
        X, M = w['X'], w['M']
        pos = torch.linspace(55000, 62000, 4096, device='cuda').long()
        for W in [1, 4, 16, 32]:
            Z = torch.cat([X[pos - k] for k in range(W)], dim=-1)
            Z = Z - Z.mean(0)
            y1 = torch.nn.functional.one_hot(M[pos], 8).float()
            tr, te = Z[:2048], Z[2048:]
            yt = y1[:2048]
            A = tr.T @ tr + 5.0 * torch.eye(tr.size(1), device='cuda')
            coef = torch.linalg.solve(A, tr.T @ yt)
            acc = float(((te @ coef).argmax(1) == M[pos][2048:]).float().mean())
            print(f'beta={beta} raw linear probe lags={W:2d}: acc={acc:.3f}')
