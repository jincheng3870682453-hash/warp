"""Autopsy of pure_novelty on World 1 (dense S=3), reproducing intrinsic_intent_lab.py exact dynamics
while recording extra diagnostics that were not logged in v3:
  - action combination counts (16 combos) and local (s_i, a_i) visit counts (4x3x2)
  - full 4x4 physical sensitivity matrix and slot->factor linear R2 matrix (r2m)
  - per-factor 1-step prediction exact accuracy (not just 4-factor joint)
  - ensemble disagreement magnitude on evaluated batches over time
"""
import json
import multiprocessing as mp
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]

from research.control.youth_palace_lab import K, N_STATE, BASE_RULES, RULES, make_q
from research.control.local_causal_slots import LocalSlotModel, LocalSlotPredictor

N_cand = 128
H_plan = 6


class Agent(torch.nn.Module):
    def __init__(self, obs_dim, l=4, ema=0.99):
        super().__init__()
        self.l = l
        self.base = LocalSlotModel(obs_dim, K, l, local_action=True, ema=ema)
        self.pred2 = LocalSlotPredictor(K, l, local_action=True)

    def encode(self, x, target=False):
        return self.base.encode(x, target)

    def predict(self, z, a):
        return self.base.predict(z, a)

    def ema_update(self):
        self.base.ema_update()


def run_one(seed):
    t0 = time.time()
    l, lr, ema = 4, 2e-3, 0.99
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 100)

    Q = make_q(991)
    s_all_np = np.stack(np.unravel_index(np.arange(81), (3, 3, 3, 3)), axis=-1).astype(np.int64)
    sig_tab_np = (np.eye(3, dtype=np.float32)[s_all_np].reshape(81, 12) @ Q.T).astype(np.float32)
    sig_tab = torch.as_tensor(sig_tab_np, dtype=torch.float32, device='cuda')
    a_vec_np = np.array([[((aid >> 3) & 1), ((aid >> 2) & 1), ((aid >> 1) & 1), (aid & 1)] for aid in range(16)], dtype=np.float32)
    a_vec_t = torch.as_tensor(a_vec_np, dtype=torch.float32, device='cuda')
    next_tab_np = np.zeros((81, 16), dtype=np.int64)
    for sid in range(81):
        s = np.unravel_index(sid, (3, 3, 3, 3))
        for aid in range(16):
            a = a_vec_np[aid].astype(np.int64)
            ns = tuple(int(RULES[BASE_RULES[i]](s[i], int(a[i]))) for i in range(K))
            next_tab_np[sid, aid] = int(np.ravel_multi_index(ns, (3, 3, 3, 3)))
    next_tab = torch.as_tensor(next_tab_np, dtype=torch.long, device='cuda')

    agent = Agent(12, l=l, ema=ema).to('cuda')
    opt = torch.optim.AdamW(agent.base.parameters(), lr=lr, weight_decay=0.0)
    opt2 = torch.optim.AdamW(agent.pred2.parameters(), lr=lr, weight_decay=0.0)

    # Fixed probe train/test split independent of action rng (audit only)
    erng = np.random.default_rng(777)
    perm = erng.permutation(81)
    pr_idx = torch.as_tensor(perm[:56], device='cuda')
    te_idx = torch.as_tensor(perm[56:], device='cuda')
    pr_labels_np = np.stack(np.unravel_index(perm[:56], (3, 3, 3, 3)), axis=-1)
    te_labels_np = np.stack(np.unravel_index(perm[56:], (3, 3, 3, 3)), axis=-1)

    cf_s = erng.integers(0, 3, size=(256, K))
    cf_mod_t = []
    for j in range(K):
        m = cf_s.copy(); m[:, j] = (m[:, j] + 1) % 3
        cf_mod_t.append(torch.as_tensor(np.ravel_multi_index(m.T, (3, 3, 3, 3)), dtype=torch.long, device='cuda'))
    cf_base_t = torch.as_tensor(np.ravel_multi_index(cf_s.T, (3, 3, 3, 3)), dtype=torch.long, device='cuda')

    # Fixed evaluation rollout states/actions for per-factor p_exact in student latent frame
    n_ev = 1200
    ev_s0 = erng.integers(0, 81, size=n_ev)
    # precompute random aid sequence per step
    ev_aid_steps = [torch.as_tensor(erng.integers(0, 16, size=n_ev), dtype=torch.long, device='cuda') for _ in range(4)]
    ev_cur_s = torch.as_tensor(ev_s0, dtype=torch.long, device='cuda')
    ev_s_labels = []
    for h in range(4):
        ev_cur_s = next_tab[ev_cur_s, ev_aid_steps[h]]
        ev_s_labels.append(np.stack(np.unravel_index(ev_cur_s.cpu().numpy(), (3, 3, 3, 3)), axis=-1))

    def evaluate(step, aid_cnt, local_cnt):
        agent.eval()
        with torch.no_grad():
            z_pr = agent.encode(sig_tab[pr_idx]).cpu().numpy().astype(np.float64)
            z_te = agent.encode(sig_tab[te_idx]).cpu().numpy().astype(np.float64)
            r2m = np.zeros((K, K)); Ws = {}
            for i in range(K):
                Xi = np.concatenate([z_pr[:, i], np.ones((len(z_pr), 1))], 1)
                for j in range(K):
                    Y = np.eye(3)[pr_labels_np[:, j]]
                    W = np.linalg.solve(Xi.T @ Xi + 1e-3 * np.eye(l + 1), Xi.T @ Y)
                    Ws[(i, j)] = W
                    r2m[i, j] = 1 - ((Xi @ W - Y) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12)
            import itertools
            best_p = max(itertools.permutations(range(K)), key=lambda p: sum(r2m[i, p[i]] for i in range(K)))
            s2f = [0] * K
            for i, j in enumerate(best_p):
                s2f[j] = i
            z_hat = np.zeros((len(z_te), K, 3))
            for f in range(K):
                i = s2f[f]
                Xi = np.concatenate([z_te[:, i], np.ones((len(z_te), 1))], 1)
                z_hat[:, f] = Xi @ Ws[(i, f)]
            z_ex = float((z_hat.argmax(-1) == te_labels_np).all(1).mean())
            perF_z = [round(float((z_hat[:, f].argmax(-1) == te_labels_np[:, f]).mean()), 3) for f in range(K)]

            # 1-step and 4-step rollout using probes fitted ON ROLLOUT latents (same-space probes)
            roll_pf = {}
            tr_s = torch.as_tensor(erng.integers(0, 81, size=1500), device='cuda') if step == -1 else None
            roll_ex = {}
            roll_pf = {}
            # use fixed pre-generated train rollout to avoid RNG drift per arm: build from fixed seed
            frng = np.random.default_rng(999)
            fs0 = torch.as_tensor(frng.integers(0, 81, size=2000), dtype=torch.long, device='cuda')
            faids = [torch.as_tensor(frng.integers(0, 16, size=2000), dtype=torch.long, device='cuda') for _ in range(4)]
            ztr = agent.encode(sig_tab[fs0])
            fcur = fs0.clone()
            ztr_hist = {}
            for h in range(1, 5):
                ztr = agent.predict(ztr, a_vec_t[faids[h - 1]])
                fcur = next_tab[fcur, faids[h - 1]]
                ztr_hist[h] = (ztr.cpu().numpy().astype(np.float64), np.stack(np.unravel_index(fcur.cpu().numpy(), (3, 3, 3, 3)), axis=-1))
            zte = agent.encode(sig_tab[torch.as_tensor(ev_s0, dtype=torch.long, device='cuda')])
            for h in range(1, 5):
                zte = agent.predict(zte, a_vec_t[ev_aid_steps[h - 1]])
                if h in (1, 4):
                    zp = zte.cpu().numpy().astype(np.float64)
                    zt_np, lbl_tr = ztr_hist[h]
                    pf = []
                    for f in range(K):
                        i = s2f[f]
                        Xtr = np.concatenate([zt_np[:, i], np.ones((len(zt_np), 1))], 1)
                        Wp = np.linalg.solve(Xtr.T @ Xtr + 1e-3 * np.eye(l + 1), Xtr.T @ np.eye(3)[lbl_tr[:, f]])
                        Xte = np.concatenate([zp[:, i], np.ones((len(zp), 1))], 1)
                        pf.append((Xte @ Wp).argmax(-1) == ev_s_labels[h - 1][:, f])
                    pf = np.stack(pf, 1)
                    roll_ex[h] = round(float(pf.all(1).mean()), 4)
                    roll_pf[h] = [round(float(pf[:, f].mean()), 3) for f in range(K)]

            sens = np.zeros((K, K))
            z0 = agent.encode(sig_tab[cf_base_t])
            for j in range(K):
                z1 = agent.encode(sig_tab[cf_mod_t[j]])
                sens[:, j] = (z1 - z0).pow(2).sum(-1).sqrt().mean(0).cpu().numpy()
            sens_row = np.round(sens / np.maximum(sens.max(1, keepdims=True), 1e-12), 2).tolist()

            # current ensemble disagreement on 512 random buffer-free uniform transitions
            us = torch.as_tensor(frng.integers(0, 81, size=512), dtype=torch.long, device='cuda')
            ua = torch.as_tensor(frng.integers(0, 2, size=(512, K)), dtype=torch.float32, device='cuda')
            p1 = agent.base.pred(agent.encode(sig_tab[us]), ua)
            p2 = agent.pred2(agent.encode(sig_tab[us]).detach(), ua)
            dis_uniform = float((p1 - p2).pow(2).sum(dim=(1, 2)).mean().item())
            # prediction mse vs target encoder on same uniform set
            mse_uniform = float(F.mse_loss(p1, agent.encode(sig_tab[next_tab[us, 0]] if False else sig_tab[us], target=True)).item()) if False else 0.0

        agent.train()
        return dict(step=step, z_exact=round(z_ex, 4), p1_exact=roll_ex[1], r4_exact=roll_ex[4],
                    perF_z=perF_z, perF_p1=roll_pf[1],
                    sens_sel_fixed_idx=round(float(np.mean([sens[i, i] ** 2 / max((sens[i] ** 2).sum(), 1e-12) for i in range(K)])), 4),
                    sens_row_norm=sens_row, r2m_diag=[round(r2m[i, best_p[i]], 3) for i in range(K)],
                    r2m_off_max=round(float(max(r2m[i, j] for i in range(K) for j in range(K) if j != best_p[i])), 3),
                    top_aid_share=round(float(aid_cnt.max() / max(aid_cnt.sum(), 1)), 3),
                    zero_aid_combos=int((aid_cnt == 0).sum()),
                    local_min=int(local_cnt.min()), local_max=int(local_cnt.max()),
                    dis_uniform=round(dis_uniform, 5))

    cap = 20000
    buf_x = torch.zeros((cap, 12), device='cuda')
    buf_xn = torch.zeros((cap, 12), device='cuda')
    buf_a = torch.zeros((cap, K), device='cuda')
    n_buf, ptr = 0, 0
    s_cur = int(rng.integers(0, 81))
    aid_cnt = np.zeros(16, dtype=np.int64)
    local_cnt = np.zeros((K, 3, 2), dtype=np.int64)
    agent.train()
    history = [evaluate(0, aid_cnt, local_cnt)]
    for step in range(1, 24001):
        x_cur = sig_tab[s_cur]
        with torch.no_grad():
            z_cur_t = agent.encode(x_cur[None]).expand(N_cand, K, l)
            cand_aids = torch.randint(0, 16, (1, N_cand, H_plan), device='cuda')
            a_seq = a_vec_t[cand_aids.reshape(-1)].reshape(N_cand, H_plan, K)
            dis_sum = torch.zeros(N_cand, device='cuda')
            zr = z_cur_t
            for h in range(H_plan):
                p1 = agent.base.pred(zr, a_seq[:, h])
                p2 = agent.pred2(zr, a_seq[:, h])
                dis_sum = dis_sum + (p1 - p2).pow(2).sum(dim=(1, 2))
                zr = p1
            best_idx = int(dis_sum.argmax().item())
            a_aid = int(rng.integers(0, 16)) if rng.random() < 0.05 else int(cand_aids[0, best_idx, 0].item())
        aid_cnt[a_aid] += 1
        st = np.unravel_index(s_cur, (3, 3, 3, 3))
        av = a_vec_np[a_aid].astype(int)
        for i in range(K):
            local_cnt[i, st[i], av[i]] += 1
        s_next = int(next_tab[s_cur, a_aid].item())
        x_next = sig_tab[s_next]
        s_cur = s_next
        buf_x[ptr] = x_cur; buf_a[ptr] = a_vec_t[a_aid]; buf_xn[ptr] = x_next
        ptr = (ptr + 1) % cap; n_buf = min(n_buf + 1, cap)
        if n_buf >= 64:
            agent.train()
            b_idx = torch.randint(0, n_buf, (64,), device='cuda')
            xb, ab, xnb = buf_x[b_idx], buf_a[b_idx], buf_xn[b_idx]
            z = agent.encode(xb)
            with torch.no_grad():
                zt = agent.encode(xnb, target=True)
            loss = F.mse_loss(agent.predict(z, ab), zt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            agent.ema_update()
            with torch.no_grad():
                zd = agent.encode(xb).detach(); ztd = zt.detach()
            loss2 = F.mse_loss(agent.pred2(zd, ab), ztd)
            opt2.zero_grad(set_to_none=True); loss2.backward(); opt2.step()
        if step % 2000 == 0:
            history.append(evaluate(step, aid_cnt, local_cnt))
    return dict(seed=seed, wall_s=round(time.time() - t0, 1), history=history,
                final_aid_hist=aid_cnt.tolist(), final_local_cnt=local_cnt.tolist())


def main():
    seeds = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [1, 2, 3]
    out = Path(__file__).resolve().parents[2] / 'results/first_principles/novelty_autopsy_w1.json'
    ctx = mp.get_context('spawn')
    with ctx.Pool(len(seeds)) as pool:
        res = pool.map(run_one, seeds)
    out.write_text(json.dumps(res, indent=2), encoding='utf-8')
    for r in res:
        print(f'=== seed {r["seed"]} ({r["wall_s"]}s) ===')
        print('  final aid hist (16 combos):', r['final_aid_hist'])
        print('  final local min/max:', min(min(x) for x in r['final_local_cnt']), max(max(x) for x in r['final_local_cnt']))
        for h in r['history']:
            print(f'  step {h["step"]:5d}: zEx={h["z_exact"]:.3f} p1={h["p1_exact"]:.3f} r4={h["r4_exact"]:.3f} | perF_p1={h["perF_p1"]} r2diag={h["r2m_diag"]} offMax={h["r2m_off_max"]:.3f} | selFix={h["sens_sel_fixed_idx"]:.3f} topAid%={h["top_aid_share"]:.2f} localMin={h["local_min"]} disU={h["dis_uniform"]}')


if __name__ == '__main__':
    main()
