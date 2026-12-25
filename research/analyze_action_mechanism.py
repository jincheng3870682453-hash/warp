"""Deep anti-self-deception X-ray on action-conditioned JEPA boundary models."""
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, 'G:/JPEA/research')
from action_jepa_boundary import build_action_world, AGGroup, make_configs


def rollout_S(w, s0, pos, a_seq, K):
    """Deterministic rollout of oscillator state s0 from positions pos with action sequence a_seq (N,K,4)."""
    omega0 = torch.tensor([0.22, 0.09, 0.035], device=s0.device, dtype=torch.float64)
    # exact mode_bias from world generation: recover not stored, approximate with constant mean?
    # Better: recover mode_bias from data: w_avg per mode estimated from empirical angular velocity.
    # Simpler: use real future mode sequence? For pure action causal effect, compare same-noise/same-mode rollout.
    # mode_bias is fixed per world; estimate via w['mode_bias'] if present else compute from physics without mode bias diff cancels!
    mb = w.get('mode_bias')
    if mb is None:
        mb = torch.zeros(8, device=s0.device, dtype=torch.float64)
    M_seq = w['M'][pos[:, None] + torch.arange(K, device=s0.device)[None, :]]  # (N,K)
    pos_cur = s0.clone().double()
    traj = []
    for k in range(K):
        m = M_seq[:, k]
        nxt = pos_cur.clone()
        for j in range(3):
            x, y = pos_cur[:, 2 * j], pos_cur[:, 2 * j + 1]
            om = omega0[j] * (1.0 + mb[m])
            r2 = x * x + y * y
            xc, yc = pos_cur[:, 2 * ((j + 1) % 3)], pos_cur[:, 2 * ((j + 1) % 3) + 1]
            dx = (1.0 - r2) * x - om * y + 0.15 * (xc - x)
            dy = om * x + (1.0 - r2) * y + 0.15 * (yc - y)
            nxt[:, 2 * j] = x + dx
            nxt[:, 2 * j + 1] = y + dy
        a = a_seq[:, k].double()
        for c in range(4):
            nxt[:, c] = torch.clamp(nxt[:, c] + a[:, c], -3.0, 3.0)
        pos_cur = nxt
        traj.append(pos_cur)
    return pos_cur, M_seq


def main():
    dev = 'cuda'
    w_norm = build_action_world(dev)
    w_viol = build_action_world(dev, seed=3031, kick_prob=0.50, kick_std=3.0)
    worlds = {'normal': w_norm, 'violent': w_viol}
    print('mode_bias (normal):', np.round(worlds['normal']['mode_bias'].cpu().numpy(), 3), flush=True)

    all_cfgs = {c['name']: c for c in make_configs()}
    targets = [
        'L6_violent_fro_cos_k4', 'L2_violent_act_k4', 'J3_act_fro_mse_k4', 'I4_act_ema095_k4',
        'I1_act_ema_k1', 'L1_violent_act_k1', 'K2_storm_act_ema_k4', 'I6_noact_ema_k1',
        'L4_violent_noact_k4', 'J4_act_fro_cos_k4',
    ]

    # Build two groups as needed
    results = []
    for name in targets:
        cfg = all_cfgs[name]
        w = worlds[cfg.get('wkey', 'normal')]
        grp = AGGroup(w, target_mode=cfg['target_mode'], loss_kind=cfg['loss_kind'],
                      pred_uses_action=cfg['pred_uses_action'])
        for seed in [0, 1]:
            t0 = time.time()
            r0 = grp.run_job(cfg, steps=4000, seed=seed)
            grp.enc.eval(); grp.pred.eval()
            N = 4096
            pos = torch.linspace(55000, 62000, N, device=dev).long()
            K = cfg['hor']
            ou_s = cfg['ou_scale']
            x_ev = w['base_x'][pos] + ou_s * w['ou_add'][pos] + w['eps'][pos] + w['spikes'][pos]
            xt_ev = w['base_x'][pos + K] + ou_s * w['ou_add'][pos + K] + w['eps'][pos + K] + w['spikes'][pos + K]
            Z = grp.enc(x_ev).float().detach()
            tenc_fn = grp.enc if cfg['target_mode'] == 'sg' else grp.tenc
            Z_t_now = tenc_fn(x_ev).float()
            Z_next = tenc_fn(xt_ev).float().detach()

            a_win = w['A'][pos[:, None] + torch.arange(8, device=dev)[None, :]] * grp.a_mask[None, :, None]
            a_flat = a_win.reshape(N, -1)
            perm = torch.randperm(N, device=dev)
            p_real = grp.pred(Z, a_flat if cfg['pred_uses_action'] else torch.zeros(N, 0, device=dev)).float()
            p_shuf = grp.pred(Z, a_flat[perm] if cfg['pred_uses_action'] else torch.zeros(N, 0, device=dev)).float()
            p_zero = grp.pred(Z, torch.zeros_like(a_flat) if cfg['pred_uses_action'] else torch.zeros(N, 0, device=dev)).float()

            half = N // 2
            # Loss comparison on held-out half: real vs shuffled vs zero actions
            e_real = (p_real[half:] - Z_next[half:]).pow(2).mean().item()
            e_shuf = (p_shuf[half:] - Z_next[half:]).pow(2).mean().item()
            e_zero = (p_zero[half:] - Z_next[half:]).pow(2).mean().item()
            gain_vs_shuf = 1.0 - e_real / max(e_shuf, 1e-12)  # >0 means knowing TRUE action beats wrong action
            gain_vs_zero = 1.0 - e_real / max(e_zero, 1e-12)

            # Kick vs quiet windows
            has_kick = (w['A'][pos[:, None] + torch.arange(K, device=dev)[None, :]].abs().sum(-1) > 0).any(-1)
            kick_frac = float(has_kick.float().mean())
            e_real_k = (p_real[half:] - Z_next[half:]).pow(2).sum(-1)[has_kick[half:]].mean().item()
            e_real_q = (p_real[half:] - Z_next[half:]).pow(2).sum(-1)[~has_kick[half:]].mean().item()

            # Confusion matrix / per-mode recall on held-out half
            Zc = Z - Z.mean(0, keepdim=True)
            A_tr = torch.cat([Zc[:half], torch.ones(half, 1, device=dev)], 1)
            A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=dev)], 1)
            reg = 5.0 * torch.eye(33, device=dev); reg[-1, -1] = 0
            M_y = w['M'][pos]
            oh = F.one_hot(M_y, 8).float()
            Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ oh[:half])
            pred_m = (A_te @ Wm).argmax(-1)
            recalls = []
            for m in range(8):
                mask = M_y[half:] == m
                recalls.append(float((pred_m[mask] == m).float().mean()))
            n_carved = sum(1 for r in recalls if r > 0.45)

            # Cross-time block generalization: train on first 60% of timeline, test on last 40% (already done above),
            # PLUS far-kNN excluding +/-80 time steps
            dmat = torch.cdist(Zc[half:], Zc)  # (N/2, N)
            t_diff = (pos[half:, None] - pos[None, :]).abs()
            dmat[t_diff < 80] = 1e9
            nn_idx = dmat.topk(15, largest=False).indices
            knn_far = float((M_y[nn_idx] == M_y[half:, None]).float().mean())

            # KMeans ARI
            km = KMeans(n_clusters=8, n_init=5, random_state=0).fit(Zc.cpu().numpy())
            ari8 = adjusted_rand_score(M_y.cpu().numpy(), km.labels_)
            km16 = KMeans(n_clusters=16, n_init=5, random_state=0).fit(Zc.cpu().numpy())
            ari16 = adjusted_rand_score(M_y.cpu().numpy(), km16.labels_)

            # Exact counterfactual S rollout: real actions vs zero actions over K steps
            a_seq_real = w['A'][pos[:, None] + torch.arange(K, device=dev)[None, :]]
            a_seq_zero = torch.zeros_like(a_seq_real)
            s_real_end, _ = rollout_S(w, w['S'][pos], pos, a_seq_real, K)
            s_zero_end, _ = rollout_S(w, w['S'][pos], pos, a_seq_zero, K)
            dS_cf = (s_real_end - s_zero_end).float()  # pure causal action effect
            # decode latent to S using target-encoder basis
            W_dec = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ (w['S'][pos] - w['S'][pos].mean(0))) if False else None
            Zn_mu = Z_next[:half].mean(0, keepdim=True)
            Zn_c = Z_next - Zn_mu
            At_tr = torch.cat([Zn_c[:half], torch.ones(half, 1, device=dev)], 1)
            reg_t = 5.0 * torch.eye(33, device=dev); reg_t[-1, -1] = 0
            S_fut = w['S'][pos + K]
            S_fut_mu = S_fut[:half].mean(0, keepdim=True)
            W_dec = torch.linalg.solve(At_tr.T @ At_tr + reg_t, At_tr.T @ (S_fut[:half] - S_fut_mu))
            dS_pred = ((p_real - p_zero) @ W_dec[:32])[half:]
            dS_true_h = dS_cf[half:]
            dS_pred_c = dS_pred - dS_pred.mean(0)
            dS_true_c = dS_true_h - dS_true_h.mean(0)
            cf_cos = float(F.cosine_similarity(dS_pred_c, dS_true_c, dim=-1).mean())
            # R2 on counterfactual delta magnitude direction
            cf_r2 = float(1.0 - ((dS_pred_c - dS_true_c).pow(2).sum() / dS_true_c.pow(2).sum().clamp_min(1e-8)).item())

            row = dict(name=name, seed=seed, K=K, linM=r0['lin_M'], R2S=r0['R2_S'], R2D=r0['R2_D'],
                       gain_shuf=round(gain_vs_shuf, 4), gain_zero=round(gain_vs_zero, 4),
                       kick_frac=round(kick_frac, 3), kick_err_ratio=round(e_real_k / max(e_real_q, 1e-8), 2),
                       n_carved=n_carved, recalls=[round(x, 2) for x in recalls],
                       knn_far=round(knn_far, 3), ari8=round(ari8, 3), ari16=round(ari16, 3),
                       cf_cos=round(cf_cos, 4), cf_r2=round(cf_r2, 4),
                       erank=r0['erank'], sec=round(time.time() - t0, 1))
            results.append(row)
            print(f"{name:24s} s{seed} linM={row['linM']:.3f} carved={n_carved} "
                  f"rec={row['recalls']} knnFar={row['knn_far']:.3f} ari8={row['ari8']:.3f} "
                  f"gShuf={row['gain_shuf']:+.4f} gZero={row['gain_zero']:+.4f} kRatio={row['kick_err_ratio']} "
                  f"cfCos={row['cf_cos']:+.3f} cfR2={row['cf_r2']:+.3f} ({row['sec']}s)", flush=True)

    import json
    with open('results/first_principles/action_mechanism_xray.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
