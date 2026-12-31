"""Deep X-ray of the surprising knn_M jump under colored-noise drift.
Controls for temporal autocorrelation (nonlocal kNN excluding neighbors within +-80 steps),
global KMeans ARI, nonlinear MLP readout accuracy, and latent jump spikes at true mode switches.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from research.dynamics.first_principles_jepa import build_world
from research.dynamics.boundary_probe_wave2 import build_ou, W2Group

OUT = Path(__file__).resolve().parents[2] / 'results' / 'first_principles'


@torch.no_grad()
def encode_at(enc, world, pos, ou_scale, sphere=False):
    x = world['base_x'][pos] + ou_scale * world['ou_add'][pos] + world['eps'][pos] + world['spikes'][pos]
    z = enc(x).float()
    if sphere:
        z = F.normalize(z, dim=-1)
    return z


def deep_metrics(enc, world, ou_scale):
    dev = world['base_x'].device
    N = 4096
    pos = torch.linspace(55000, 62000, N, device=dev).long()
    Z = encode_at(enc, world, pos, ou_scale)
    Zn = (Z - Z.mean(0)) / Z.std(0).clamp_min(1e-5)
    M = world['M'][pos]
    M_np = M.cpu().numpy()

    # 1) Local vs NON-LOCAL kNN (exclude neighbors within +-80 time steps)
    dist = torch.cdist(Zn, Zn)
    dt_mask = (pos[:, None] - pos[None, :]).abs() < 80
    dist_loc = dist.clone()
    dist_loc.fill_diagonal_(1e9)
    local_idx = dist_loc.topk(15, largest=False).indices
    knn_local = float((M[local_idx] == M[:, None]).float().mean())

    dist_nonloc = dist.masked_fill(dt_mask, 1e9)
    nonloc_idx = dist_nonloc.topk(15, largest=False).indices
    knn_nonloc = float((M[nonloc_idx] == M[:, None]).float().mean())
    # also k=1 nonlocal and purity within top 50 nonlocal
    knn_nonloc_1 = float((M[nonloc_idx[:, 0]] == M).float().mean())

    # 2) KMeans(8) global clustering ARI / NMI on GPU or CPU
    km = KMeans(n_clusters=8, n_init=5, random_state=0).fit(Zn.cpu().numpy())
    ari = float(adjusted_rand_score(M_np, km.labels_))
    nmi = float(normalized_mutual_info_score(M_np, km.labels_))

    # 3) Nonlinear MLP probe (half fit / half test)
    torch.manual_seed(0)
    head = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 8)).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    half = N // 2
    for _ in range(200):
        opt.zero_grad()
        loss = F.cross_entropy(head(Zn[:half]), M[:half])
        loss.backward()
        opt.step()
    with torch.no_grad():
        mlp_acc = float((head(Zn[half:]).argmax(-1) == M[half:]).float().mean())

    # 4) Mode-switch jump ratio on a CONTIGUOUS 6000-frame trajectory (no frame skipping!)
    t0 = 55500
    tpos = torch.arange(t0, t0 + 6000, device=dev)
    Zt = encode_at(enc, world, tpos, ou_scale)
    step_jump = (Zt[1:] - Zt[:-1]).norm(dim=-1)  # jump from t to t+1
    M_seq = world['M'][tpos]
    switch_mask = (M_seq[1:] != M_seq[:-1])
    med_jump = step_jump.median().clamp_min(1e-6)
    switch_ratio = float(step_jump[switch_mask].median() / med_jump) if switch_mask.any() else 0.0
    # percentile of switch jumps within overall jump distribution (>0.5 means switches jump more)
    pct = (step_jump[:, None] < step_jump[switch_mask][None, :]).float().mean() if switch_mask.any() else 0.5

    return dict(knn_local=round(knn_local, 3), knn_nonloc15=round(knn_nonloc, 3),
                knn_nonloc1=round(knn_nonloc_1, 3), km_ari8=round(ari, 3), km_nmi8=round(nmi, 3),
                mlp_acc=round(mlp_acc, 3), switch_jump_ratio=round(switch_ratio, 2),
                switch_jump_pct=round(float(pct), 3))


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    world = build_ou(build_world('cuda'))
    # Note: boundary_probe_wave2 group runs at ou_scale given per cfg; build cfg manually
    specs = [
        ('ref_noOU_ema_k1', 'mlp', 'ema', 1, 0.0),
        ('G1_ou3_ema_k1', 'mlp', 'ema', 1, 3.0),
        ('H1_ou6_ema_k1', 'mlp', 'ema', 1, 6.0),
        ('G2_ou3_ema_k8', 'mlp', 'ema', 8, 3.0),
        ('G4_ou3_ema_k64', 'mlp', 'ema', 64, 3.0),
        ('G7_ou3_fro_cos_k8', 'mlp', 'fro', 8, 3.0),
    ]
    cfg_map = {
        'ref_noOU_ema_k1': dict(name='ref_noOU_ema_k1', multih=False, hor=1, ema=0.99, ou_scale=0.0),
        'G1_ou3_ema_k1': dict(name='G1_ou3_ema_k1', multih=False, hor=1, ema=0.99, ou_scale=3.0),
        'H1_ou6_ema_k1': dict(name='H1_ou6_ema_k1', multih=False, hor=1, ema=0.99, ou_scale=6.0),
        'G2_ou3_ema_k8': dict(name='G2_ou3_ema_k8', multih=False, hor=8, ema=0.99, ou_scale=3.0),
        'G4_ou3_ema_k64': dict(name='G4_ou3_ema_k64', multih=False, hor=64, ema=0.99, ou_scale=3.0),
        'G7_ou3_fro_cos_k8': dict(name='G7_ou3_fro_cos_k8', multih=False, hor=8, ema=0.99, ou_scale=3.0),
    }

    out_rows = []
    cache_grp = {}
    for name, pk, tm, hor, ou_s in specs:
        tm_eff = 'fro' if tm == 'fro' else tm
        key = (pk, tm_eff)
        if key not in cache_grp:
            cache_grp[key] = W2Group(world, pred_kind=pk, target_mode=tm_eff, loss_kind='cos' if 'cos' in name else 'mse')
        grp = cache_grp[key]
        for seed in range(3):
            grp.reset_state(seed=seed * 1000 + 23, hor=hor, ema=0.99, ou_scale=ou_s)
            rng = np.random.default_rng(seed * 999 + 5)
            grp.enc.train()
            for step in range(4000):
                grp.step_buf.fill_(step)
                grp.g.replay()
            torch.cuda.synchronize()
            m = deep_metrics(grp.enc, world, ou_s)
            m.update(dict(name=name, seed=seed))
            out_rows.append(m)
            print(f"{name:20s} s{seed} nonloc1={m['knn_nonloc1']:.3f} nonloc15={m['knn_nonloc15']:.3f} "
                  f"loc15={m['knn_local']:.3f} ARI8={m['km_ari8']:.3f} mlp={m['mlp_acc']:.3f} "
                  f"switchRatio={m['switch_jump_ratio']} pct={m['switch_jump_pct']}", flush=True)

    (OUT / 'fp_ou_deep_xray.json').write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
