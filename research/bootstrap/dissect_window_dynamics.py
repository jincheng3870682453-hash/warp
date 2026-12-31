# -*- coding: utf-8 -*-
"""
Fine-grained dissection of the first 600 steps inside the clean birth window.
What are the online encoder, EMA teacher, predictor, and each of the 8 modes doing
at 25-step resolution? Compare win=200 (clean birth then full decoy) vs win=0 (decoy all along).
Loss is pure MSE + EMA throughout; ground-truth labels used ONLY for post-hoc probes.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans

from research.dynamics.mode_gate_phase_transition import build_gate_world, EncMLP
from research.bootstrap.nucleation_window_test import WindowPureJEPA

OUT_DIR = Path(__file__).resolve().parents[2] / 'results/first_principles'


def reset_like_run_job(grp, seed):
    torch.manual_seed(seed * 1000 + 31)
    grp.enc.load_state_dict(EncMLP(x_dim=128 * grp.ctx).to(grp.device).state_dict())
    grp.tenc.load_state_dict(grp.enc.state_dict())
    torch.manual_seed(seed * 1000 + 531)
    for m in grp.pred.modules():
        if isinstance(m, nn.Linear):
            m.reset_parameters()
    for st in grp.opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                v.zero_()
    grp.enc.train(); grp.pred.train()


import torch.nn as nn


@torch.no_grad()
def probe_all(grp, w, pos):
    """Evaluate on FULL world frames (with decoy) for honest state probes."""
    half = pos.numel() // 2
    dev = grp.device
    N = pos.numel()
    xin = w['base_x'][pos] + w['eps'][pos] + w['spikes'][pos]
    xt = w['base_x'][pos + grp.hor] + w['eps'][pos + grp.hor] + w['spikes'][pos + grp.hor]
    # fixed full-decoy context for clean comparison across step<win and step>=win
    if grp.ctx > 1:
        xin = torch.cat([w['base_x'][pos + off] + w['eps'][pos + off] + w['spikes'][pos + off] for off in grp.ctx_offsets], 1)
        xt = torch.cat([w['base_x'][pos + grp.hor + off] + w['eps'][pos + grp.hor + off] + w['spikes'][pos + grp.hor + off] for off in grp.ctx_offsets], 1)
    else:
        xin = w['base_x'][pos] + w['eps'][pos] + w['spikes'][pos]
        xt = w['base_x'][pos + grp.hor] + w['eps'][pos + grp.hor] + w['spikes'][pos + grp.hor]

    Z = grp.enc(xin).float()
    Zt = grp.tenc(xt).float()
    # Use a FLAT predictor input (mean over ctx frames or current z) — here ctx=1 so Z is direct
    a_dummy = torch.zeros(N, 0, device=dev)
    out = grp.pred(Z).float()
    loss_vec = (out - Zt).pow(2).mean(-1)  # per-sample MSE against EMA target

    M = w['M'][pos]
    M_next = w['M'][pos + grp.hor]
    switched = (M != M_next).float()

    def ridge(X, Y):
        mu = X[:half].mean(0, keepdim=True)
        sd = X[:half].std(0, keepdim=True) + 1e-5
        Xc = (X - mu) / sd
        ym = Y[:half].mean(0, keepdim=True)
        A = torch.cat([Xc[:half], torch.ones(half, 1, device=dev)], 1)
        B = torch.cat([Xc[half:], torch.ones(N - half, 1, device=dev)], 1)
        reg = 5.0 * torch.eye(A.shape[1], device=dev); reg[-1, -1] = 0
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (Y[:half] - ym))
        return B @ Wm + ym

    oh = F.one_hot(M, 8).float()
    pm = ridge(Z, oh).argmax(-1)
    linM = float((pm == M[half:]).float().mean())
    recalls = [round(float((pm[M[half:] == m] == m).float().mean()), 2) for m in range(8)]

    oh_next = F.one_hot(M_next, 8).float()
    linM_out = float((ridge(out, oh_next).argmax(-1) == M_next[half:]).float().mean())
    linM_tgt = float((ridge(Zt, oh_next).argmax(-1) == M_next[half:]).float().mean())

    def r2(Y):
        p = ridge(Z, Y)
        ym = Y[:half].mean(0)
        return float((1 - (Y[half:] - p).pow(2).mean(0) / Y[half:].var(0).clamp_min(1e-8)).mean())

    r2_D = r2(w['D'][pos])
    r2_V = r2(w['V'][pos])

    # Prediction MSE split by whether mode switched during horizon
    sw = switched[half:]
    mse_sw = float(loss_vec[half:][sw > 0.5].mean()) if (sw > 0.5).any() else 0.0
    mse_stay = float(loss_vec[half:][sw < 0.5].mean()) if (sw < 0.5).any() else 0.0
    # Normalize MSE by target variance per sample to make scale-invariant
    tgt_var = float(Zt[half:].var(0).mean().item())
    mse_sw_n = mse_sw / max(tgt_var, 1e-8)
    mse_stay_n = mse_stay / max(tgt_var, 1e-8)

    # Cluster geometry: mean intra-mode distance vs inter-mode centroid distance
    Zc = Z - Z.mean(0, keepdim=True)
    cents = []
    for m in range(8):
        cents.append(Zc[M == m].mean(0))
    cents = torch.stack(cents, 0)
    cc = F.normalize(cents, dim=-1)
    cos_sim = cc @ cc.T
    off_mask = ~torch.eye(8, dtype=torch.bool, device=dev)
    inter_cos = float(cos_sim[off_mask].mean())  # lower (negative/near 0) = orthogonal clusters

    ari = adjusted_rand_score(M.cpu().numpy(), KMeans(n_clusters=8, n_init=2, random_state=0).fit_predict(Zc.cpu().numpy()))

    return dict(
        linM=round(linM, 3), linM_pred_out=round(linM_out, 3), linM_target=round(linM_tgt, 3),
        R2_D=round(r2_D, 3), R2_V=round(r2_V, 3),
        mse_switch_norm=round(mse_sw_n, 4), mse_stay_norm=round(mse_stay_n, 4),
        inter_centroid_cos=round(inter_cos, 3), km_ari=round(ari, 3),
        recalls=recalls,
    )


def run_condition(beta, win, seed, steps=600, fine_until=600, fine_every=25):
    w = build_gate_world('cuda', beta=beta)
    grp = WindowPureJEPA(w, win_steps=win, ctx=1, lag=4, hor=4, ema=0.99)
    grp.win_buf.fill_(win)
    grp.name = f'dissect_b{beta}_w{win}_s{seed}'
    reset_like_run_job(grp, seed)
    N = 4096
    pos = torch.linspace(55000, 62000, N, device=grp.device).long()

    # Step 0 snapshot
    out = []
    p0 = probe_all(grp, w, pos)
    p0['step'] = 0
    out.append(p0)

    cur = 0
    # 0-600 every 25 steps; beyond 600 coarser if requested (not needed here)
    targets = list(range(fine_every, fine_until + 1, fine_every))
    for t in targets:
        for s in range(cur, t):
            grp.step_buf.fill_(s)
            grp.g.replay()
        torch.cuda.synchronize()
        cur = t
        p = probe_all(grp, w, pos)
        p['step'] = t
        out.append(p)
    return out


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    results = {}
    # Key cases: beta=0.05 (win 0 fail vs win 200 perfect) and beta=0.1 (win 0 partial vs win 200 perfect)
    for beta, win, seed in [(0.05, 0, 0), (0.05, 200, 0), (0.1, 200, 0)]:
        t0 = time.time()
        key = f'b{beta}_win{win}_s{seed}'
        res = run_condition(beta, win, seed, steps=600)
        results[key] = res
        print(f'=== {key} ({time.time() - t0:.1f}s) ===', flush=True)
        print(f"{'step':>4s} {'linZ':>5s} {'linT':>5s} {'linOut':>6s} {'R2_D':>5s} {'R2_V':>5s} {'mseSw':>6s} {'mseStay':>7s} {'cosC':>6s} {'ARI':>5s}  recalls", flush=True)
        for r in res:
            print(f"{r['step']:4d} {r['linM']:5.3f} {r['linM_target']:5.3f} {r['linM_pred_out']:6.3f} {r['R2_D']:5.2f} {r['R2_V']:5.2f} "
                  f"{r['mse_switch_norm']:6.3f} {r['mse_stay_norm']:7.3f} {r['inter_centroid_cos']:6.2f} {r['km_ari']:5.2f}  {r['recalls']}", flush=True)
        (OUT_DIR / 'fp_window_dissection.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
