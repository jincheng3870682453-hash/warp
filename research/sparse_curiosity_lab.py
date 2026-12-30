"""Option B: give intrinsic curiosity a FAIR home field -- a sparse / hard-to-reach world where
uniform random button pressing is strongly skewed and misses deep transitions.

World ("climb-slip corridor"):
  - K=4 independent knobs, each with S=12 positions s_i in {0..11} (20736 joint states).
  - Observation x = onehot_48(s) @ Q48.T (fixed random orthogonal mix, no labels given to agent).
  - Local deterministic transitions (slot i depends ONLY on s_i and its own button bit b_i = a_i):
      b_i = 0: (s_i + 1) mod 12              (climb one rung, wrap at top)
      b_i = 1: max(s_i - Ls[i], 0)           (slip down Ls[i] rungs; Ls = [2, 2, 3, 1])
  - Verified BEFORE running arms:
      * Under uniform coverage of local (s_i, a_i), pure MSE with LocalSlotModel(l=24, local_action=True)
        reaches z_all4 = 1.000, p_all4 = 1.000 -> model class is sufficient, rules are local-learnable.
      * Under uniform random buttons (24000 steps), local pair visits span 1..5500 (skew ~376x in
        stationary distribution), states with >=2 coords >=6 occupy ~4% of experience, and all-4-deep
        states are visited 0 times. Expected hitting time to s_i=11 is ~1200 steps for one knob.
      * BFS: 100% of state pairs mutually reachable (median shortest path 9, max 16).

Four arms (identical network, batch size 64, replay capacity 20000, lr, EMA teacher, pure MSE):
  intent_competence : frontier goals from own experience (distance-band "jump-just-reachable") + MPC
  intent_plain      : random goals from own experience + MPC
  pure_novelty      : ensemble disagreement (pred vs pred2) action selection
  random_explore    : uniform random buttons

Pre-registered stop rule: if intent_competence fails to beat random_explore on deep map quality
(deep_p_exact / map quality) and goal-reaching in this world where random is handicapped, STOP and report.
"""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))

from local_causal_slots import LocalSlotModel, LocalSlotPredictor

K = 4
S = 12
N_ST = S ** K  # 20736
OBS_DIM = K * S  # 48
LS = [2, 2, 3, 1]


def build_world(device):
    rng = np.random.default_rng(991)
    Q48, _ = np.linalg.qr(rng.normal(size=(OBS_DIM, OBS_DIM)))
    Q48 = Q48.astype(np.float32)
    s_int = np.stack(np.unravel_index(np.arange(N_ST), (S,) * K), axis=-1).astype(np.int64)
    sig_np = np.zeros((N_ST, OBS_DIM), dtype=np.float32)
    for i in range(K):
        sig_np[np.arange(N_ST), i * S + s_int[:, i]] = 1.0
    sig_np = (sig_np @ Q48.T).astype(np.float32)
    a_vec_np = np.array([[((aid >> (3 - i)) & 1) for i in range(K)] for aid in range(16)], dtype=np.float32)
    next_np = np.zeros((N_ST, 16), dtype=np.int64)
    for aid in range(16):
        bits = a_vec_np[aid].astype(np.int64)
        ns = np.stack([np.where(bits[i] == 0, (s_int[:, i] + 1) % S, np.maximum(s_int[:, i] - LS[i], 0))
                       for i in range(K)], axis=1)
        next_np[:, aid] = np.ravel_multi_index(ns.T, (S,) * K)
    return (torch.as_tensor(sig_np, device=device),
            torch.as_tensor(a_vec_np, dtype=torch.float32, device=device),
            torch.as_tensor(next_np, dtype=torch.long, device=device),
            next_np, s_int)


class SparseAgent(nn.Module):
    def __init__(self, l=24, ema=0.99):
        super().__init__()
        self.l = l
        self.base = LocalSlotModel(OBS_DIM, K, l, local_action=True, ema=ema)
        self.pred2 = LocalSlotPredictor(K, l, local_action=True)

    def encode(self, x, target=False):
        return self.base.encode(x, target)

    def predict(self, z, a):
        return self.base.predict(z, a)

    def ema_update(self):
        self.base.ema_update()


def plan_traj_min_aids(agent, z_cur, z_goal, a_vec_t, N_cand, H_plan, device):
    B = z_cur.shape[0]
    cand_aids = torch.randint(0, 16, (B, N_cand, H_plan), device=device)
    zr = z_cur.unsqueeze(1).expand(B, N_cand, K, agent.l).reshape(B * N_cand, K, agent.l)
    best_dist = None
    for h in range(H_plan):
        ah = a_vec_t[cand_aids[:, :, h].reshape(-1)]
        zr = agent.predict(zr, ah)
        zb = zr.reshape(B, N_cand, K, agent.l)
        d = (zb - z_goal.unsqueeze(1)).pow(2).sum(dim=(2, 3))
        best_dist = d if best_dist is None else torch.minimum(best_dist, d)
    best_c = best_dist.argmin(dim=1)
    return cand_aids[torch.arange(B, device=device), best_c, 0]


def run_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    arm = job.get('arm', 'intent_competence')
    steps = int(job.get('steps', 24000))
    l = int(job.get('l', 24))
    lr = float(job.get('lr', 3e-3))
    ema = float(job.get('ema', 0.99))
    eval_every = int(job.get('eval_every', 2000))

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 100)

    sig_tab, a_vec_t, next_tab, next_np, s_int_np = build_world(device)
    agent = SparseAgent(l=l, ema=ema).to(device)
    opt = torch.optim.AdamW(agent.base.parameters(), lr=lr, weight_decay=0.0)
    opt2 = torch.optim.AdamW(agent.pred2.parameters(), lr=lr, weight_decay=0.0)

    # ---- Fixed evaluation benchmark tensors (pre-generated once with independent RNG -> identical across arms) ----
    erng = np.random.default_rng(20261226)
    perm = erng.permutation(N_ST)
    pr_sids = torch.as_tensor(perm[:6000], device=device)
    te_sids = torch.as_tensor(perm[6000:10000], device=device)
    pr_labels = s_int_np[perm[:6000]]
    te_labels = s_int_np[perm[6000:10000]]
    pr_aids = torch.as_tensor(erng.integers(0, 16, size=6000), dtype=torch.long, device=device)
    te_aids = torch.as_tensor(erng.integers(0, 16, size=4000), dtype=torch.long, device=device)
    pr_ns_labels = s_int_np[next_np[perm[:6000], pr_aids.cpu().numpy()]]
    te_ns_labels = s_int_np[next_np[perm[6000:10000], te_aids.cpu().numpy()]]

    deep_mask = (s_int_np.mean(axis=1) >= 6.0)
    deep_pool = np.where(deep_mask)[0]
    deep_sids_np = erng.choice(deep_pool, size=4000, replace=True)
    deep_aids_np = erng.integers(0, 16, size=4000)
    deep_sids = torch.as_tensor(deep_sids_np, dtype=torch.long, device=device)
    deep_aids = torch.as_tensor(deep_aids_np, dtype=torch.long, device=device)
    deep_ns_labels = s_int_np[next_np[deep_sids_np, deep_aids_np]]

    r4_a_pr = torch.as_tensor(erng.integers(0, 16, size=(4000, 4)), dtype=torch.long, device=device)
    r4_a_te = torch.as_tensor(erng.integers(0, 16, size=(4000, 4)), dtype=torch.long, device=device)
    cur_p = perm[:4000].copy()
    cur_t = perm[6000:10000].copy()
    for h in range(4):
        cur_p = next_np[cur_p, r4_a_pr[:, h].cpu().numpy()]
        cur_t = next_np[cur_t, r4_a_te[:, h].cpu().numpy()]
    r4_lbl_pr = s_int_np[cur_p]
    r4_lbl_te = s_int_np[cur_t]

    cf_s = erng.integers(0, S, size=(256, K))
    cf_base_t = torch.as_tensor(np.ravel_multi_index(cf_s.T, (S,) * K), dtype=torch.long, device=device)
    cf_mod_t = []
    for j in range(K):
        m = cf_s.copy()
        m[:, j] = (m[:, j] + 1) % S
        cf_mod_t.append(torch.as_tensor(np.ravel_multi_index(m.T, (S,) * K), dtype=torch.long, device=device))

    g_init_sids = torch.as_tensor(erng.integers(0, N_ST, size=128), dtype=torch.long, device=device)
    g_mod_sids_np = np.ravel_multi_index(erng.integers(0, 8, size=(128, K)).T, (S,) * K)
    g_mod_sids = torch.as_tensor(g_mod_sids_np, dtype=torch.long, device=device)

    def ridge_fit(X, Y, reg=1e-2):
        reg_m = reg * np.eye(X.shape[1]); reg_m[-1, -1] = 0.0
        return np.linalg.solve(X.T @ X + reg_m, X.T @ Y)

    def run_eval(ep_step, local_cnt):
        agent.eval()
        with torch.no_grad():
            z_pr = agent.encode(sig_tab[pr_sids]).cpu().numpy().astype(np.float64)
            z_te = agent.encode(sig_tab[te_sids]).cpu().numpy().astype(np.float64)
            zpr_a = agent.predict(agent.encode(sig_tab[pr_sids]), a_vec_t[pr_aids]).cpu().numpy().astype(np.float64)
            zte_a = agent.predict(agent.encode(sig_tab[te_sids]), a_vec_t[te_aids]).cpu().numpy().astype(np.float64)
            zdeep_a = agent.predict(agent.encode(sig_tab[deep_sids]), a_vec_t[deep_aids]).cpu().numpy().astype(np.float64)

            # Fit current-state probes per slot per factor
            W_cur = np.zeros((K, K, l + 1, S))
            r2m = np.zeros((K, K))
            for i in range(K):
                Xi = np.concatenate([z_pr[:, i], np.ones((len(z_pr), 1))], 1)
                for j in range(K):
                    Y = np.eye(S)[pr_labels[:, j]]
                    W = ridge_fit(Xi, Y)
                    W_cur[i, j] = W
                    r2m[i, j] = 1.0 - ((Xi @ W - Y) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12)
            best_p = max(itertools.permutations(range(K)), key=lambda p: sum(r2m[i, p[i]] for i in range(K)))
            s2f = [0] * K
            for i, j in enumerate(best_p):
                s2f[j] = i

            z_hat = np.zeros((len(z_te), K, S))
            for f in range(K):
                i = s2f[f]
                Xi = np.concatenate([z_te[:, i], np.ones((len(z_te), 1))], 1)
                z_hat[:, f] = Xi @ W_cur[i, f]
            z_exact = float((z_hat.argmax(-1) == te_labels).all(1).mean())

            # Prediction probes fit in PREDICTED latent space on uniform training transitions
            W_pred = np.zeros((K, K, l + 1, S))
            for i in range(K):
                Xi = np.concatenate([zpr_a[:, i], np.ones((len(zpr_a), 1))], 1)
                for f in range(K):
                    Y = np.eye(S)[pr_ns_labels[:, f]]
                    W_pred[i, f] = ridge_fit(Xi, Y)

            p_per_f = np.zeros((K, len(zte_a)), dtype=bool)
            dp_per_f = np.zeros((K, len(zdeep_a)), dtype=bool)
            for f in range(K):
                i = s2f[f]
                Xi = np.concatenate([zte_a[:, i], np.ones((len(zte_a), 1))], 1)
                p_per_f[f] = (Xi @ W_pred[i, f]).argmax(-1) == te_ns_labels[:, f]
                Xd = np.concatenate([zdeep_a[:, i], np.ones((len(zdeep_a), 1))], 1)
                dp_per_f[f] = (Xd @ W_pred[i, f]).argmax(-1) == deep_ns_labels[:, f]
            p_exact = float(p_per_f.all(0).mean())
            deep_p_exact = float(dp_per_f.all(0).mean())
            deep_p_min_f = float(dp_per_f.mean(1).min())

            # 4-step open-loop rollout in student space
            zp4_pr = agent.encode(sig_tab[pr_sids[:4000]])
            for h in range(4):
                zp4_pr = agent.predict(zp4_pr, a_vec_t[r4_a_pr[:, h]])
            zp4_te = agent.encode(sig_tab[te_sids])
            for h in range(4):
                zp4_te = agent.predict(zp4_te, a_vec_t[r4_a_te[:, h]])
            zp4_pr_np = zp4_pr.cpu().numpy().astype(np.float64)
            zp4_te_np = zp4_te.cpu().numpy().astype(np.float64)
            r4_hat = np.zeros((len(zp4_te), K, S))
            for f in range(K):
                i = s2f[f]
                Xtr = np.concatenate([zp4_pr_np[:, i], np.ones((len(zp4_pr_np), 1))], 1)
                W4 = ridge_fit(Xtr, np.eye(S)[r4_lbl_pr[:, f]])
                Xte = np.concatenate([zp4_te_np[:, i], np.ones((len(zp4_te_np), 1))], 1)
                r4_hat[:, f] = Xte @ W4
            roll4_ex = float((r4_hat.argmax(-1) == r4_lbl_te).all(1).mean())

            # Probe-free intervention selectivity
            sens = np.zeros((K, K))
            z0 = agent.encode(sig_tab[cf_base_t])
            for j in range(K):
                z1 = agent.encode(sig_tab[cf_mod_t[j]])
                sens[:, j] = (z1 - z0).pow(2).sum(-1).sqrt().mean(0).cpu().numpy()
            sens_sel = float(np.mean([sens[i, i] ** 2 / max((sens[i] ** 2).sum(), 1e-12) for i in range(K)]))

            # Standardized model-based goal-reaching: open-loop best-of-N (N_cand=1024, H=12, top 4 seqs from start)
            N_cand, H = 1024, 12
            zg = agent.encode(sig_tab[g_mod_sids])
            B = len(g_init_sids)
            best_seqs = []
            for rep in range(4):
                cand_aids = torch.randint(0, 16, (B, N_cand, H), device=device)
                zr = agent.encode(sig_tab[g_init_sids]).unsqueeze(1).expand(B, N_cand, K, l).reshape(B * N_cand, K, l)
                best_d = torch.full((B, N_cand), 1e9, device=device)
                for h in range(H):
                    zr = agent.predict(zr, a_vec_t[cand_aids[:, :, h].reshape(-1)])
                    zb = zr.reshape(B, N_cand, K, l)
                    d = (zb - zg.unsqueeze(1)).pow(2).sum(dim=(2, 3))
                    best_d = torch.minimum(best_d, d)
                top_seq = cand_aids[torch.arange(B, device=device), best_d.argmin(dim=1)]
                best_seqs.append(top_seq)
            mod_hit = torch.zeros(B, dtype=torch.bool, device=device)
            best_ham = torch.full((B,), K, dtype=torch.float32, device=device)
            glbl = torch.as_tensor(np.stack(np.unravel_index(g_mod_sids_np, (S,) * K), axis=-1), device=device)
            for seq in best_seqs:
                sc = g_init_sids.clone()
                for h in range(H):
                    sc = next_tab[sc, seq[:, h]]
                    mod_hit |= (sc == g_mod_sids)
            # compute best factor match via numpy along best_seqs[0] for speed
            best_fac = np.zeros(B)
            b0 = best_seqs[0].cpu().numpy()
            sc_np = g_init_sids.cpu().numpy()
            gl_np = np.stack(np.unravel_index(g_mod_sids_np, (S,) * K), axis=-1)
            for h in range(H):
                sc_np = next_np[sc_np, b0[:, h]]
                sl_np = np.stack(np.unravel_index(sc_np, (S,) * K), axis=-1)
                best_fac = np.maximum(best_fac, (sl_np == gl_np).mean(1))
            mod_goal_hit = float(mod_hit.float().mean().item())

        agent.train()
        min_pair = int(local_cnt.min())
        return dict(
            step=ep_step, z_exact=round(z_exact, 4), p_exact=round(p_exact, 4),
            deep_p_exact=round(deep_p_exact, 4), deep_p_min_f=round(deep_p_min_f, 4),
            roll4_ex=round(roll4_ex, 4), sens_sel=round(sens_sel, 4),
            mod_goal_hit=round(mod_goal_hit, 4), mod_goal_best_fac=round(float(best_fac.mean()), 4),
            min_pair_visits=min_pair,
        )

    agent.train()
    local_cnt = np.zeros((K, S, 2), dtype=np.int64)
    history = [run_eval(0, local_cnt)]
    s_cur = int(rng.integers(0, N_ST))
    cap = 20000
    buf_x = torch.zeros((cap, OBS_DIM), dtype=torch.float32, device=device)
    buf_xn = torch.zeros((cap, OBS_DIM), dtype=torch.float32, device=device)
    buf_a = torch.zeros((cap, K), dtype=torch.float32, device=device)
    obs_hist = torch.zeros((cap, OBS_DIM), dtype=torch.float32, device=device)
    n_buf, ptr = 0, 0
    episode_goal = None
    H_goal = 16
    N_cand, H_plan = 256, 10

    for step in range(1, steps + 1):
        x_cur = sig_tab[s_cur]
        if arm.startswith('intent'):
            valid = min(n_buf, cap)
            if valid < 64:
                episode_goal = None
                a_aid = int(rng.integers(0, 16))
            else:
                if (step - 1) % H_goal == 0 or episode_goal is None:
                    idx_pool = torch.randint(0, valid, (32,), device=device)
                    cand_goals_x = obs_hist[idx_pool]
                    with torch.no_grad():
                        cand_zg = agent.encode(cand_goals_x, target=False)
                    if arm == 'intent_plain':
                        gi = int(rng.integers(0, 32))
                        episode_goal = cand_zg[gi:gi + 1].detach()
                    else:
                        zt_now = agent.encode(x_cur[None], target=False)
                        d_now = (cand_zg - zt_now).pow(2).sum(dim=(1, 2)).sqrt()
                        med = d_now.median()
                        q25 = torch.quantile(d_now, 0.25)
                        mask = (d_now >= q25) & (d_now <= med + (d_now.max() - med) * 0.15)
                        cand_idx = torch.where(mask)[0]
                        gi = int(cand_idx[torch.randint(0, len(cand_idx), (1,))].item()) if len(cand_idx) > 0 else int(torch.randint(0, 32, (1,)).item())
                        episode_goal = cand_zg[gi:gi + 1].detach()
                with torch.no_grad():
                    z_cur_t = agent.encode(x_cur[None])
                    if rng.random() < 0.05:
                        a_aid = int(rng.integers(0, 16))
                    else:
                        a_aid = int(plan_traj_min_aids(agent, z_cur_t, episode_goal, a_vec_t, N_cand, H_plan, device).item())
        elif arm == 'pure_novelty':
            with torch.no_grad():
                z_cur_t = agent.encode(x_cur[None]).expand(N_cand, K, l)
                cand_aids = torch.randint(0, 16, (1, N_cand, H_plan), device=device)
                a_seq = a_vec_t[cand_aids.reshape(-1)].reshape(N_cand, H_plan, K)
                dis_sum = torch.zeros(N_cand, device=device)
                zr = z_cur_t
                for h in range(H_plan):
                    p1 = agent.base.pred(zr, a_seq[:, h])
                    p2 = agent.pred2(zr, a_seq[:, h])
                    dis_sum = dis_sum + (p1 - p2).pow(2).sum(dim=(1, 2))
                    zr = p1
                best_idx = int(dis_sum.argmax().item())
                a_aid = int(rng.integers(0, 16)) if rng.random() < 0.05 else int(cand_aids[0, best_idx, 0].item())
        else:
            a_aid = int(rng.integers(0, 16))

        # Audit local (s_i, a_i) pair visit BEFORE stepping
        st_lbl = np.unravel_index(s_cur, (S,) * K)
        bits = a_vec_t[a_aid].cpu().numpy().astype(int)
        for i in range(K):
            local_cnt[i, st_lbl[i], bits[i]] += 1

        s_next = int(next_tab[s_cur, a_aid].item())
        x_next = sig_tab[s_next]
        s_cur = s_next

        buf_x[ptr] = x_cur
        buf_a[ptr] = a_vec_t[a_aid]
        buf_xn[ptr] = x_next
        obs_hist[ptr] = x_cur
        ptr = (ptr + 1) % cap
        n_buf = min(n_buf + 1, cap)

        if n_buf >= 64:
            agent.train()
            b_idx = torch.randint(0, n_buf, (64,), device=device)
            xb, ab, xnb = buf_x[b_idx], buf_a[b_idx], buf_xn[b_idx]
            z = agent.encode(xb)
            with torch.no_grad():
                zt = agent.encode(xnb, target=True)
            loss = F.mse_loss(agent.predict(z, ab), zt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            agent.ema_update()

            with torch.no_grad():
                zd = agent.encode(xb).detach()
                ztd = zt.detach()
            loss2 = F.mse_loss(agent.pred2(zd, ab), ztd)
            opt2.zero_grad(set_to_none=True)
            loss2.backward()
            opt2.step()

        if step % eval_every == 0 or step == steps:
            history.append(run_eval(step, local_cnt))

    k_q = max(1, len(history) // 4)
    late = history[-k_q:]
    early = history[1:1 + k_q]

    def m(xs, key):
        return round(float(np.mean([x[key] for x in xs])), 4)

    return dict(
        job=job, arm=arm, seed=seed, steps=steps, wall_s=round(time.time() - t0, 1),
        local_pair_min=int(local_cnt.min()), local_pair_median=float(np.median(local_cnt)),
        history=history,
        summary=dict(
            z_ex_late=m(late, 'z_exact'), p_ex_late=m(late, 'p_exact'),
            deep_p_ex_late=m(late, 'deep_p_exact'), deep_p_min_f_late=m(late, 'deep_p_min_f'),
            roll4_late=m(late, 'roll4_ex'), sens_sel_late=m(late, 'sens_sel'),
            mod_goal_hit_late=m(late, 'mod_goal_hit'), mod_goal_hit_early=m(early, 'mod_goal_hit'),
            mod_goal_hit_final=history[-1]['mod_goal_hit'],
            deep_p_ex_final=history[-1]['deep_p_exact'], z_ex_final=history[-1]['z_exact'],
        ),
    )


def _worker(job):
    try:
        torch.cuda.init()
        return run_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def job_key(j):
    return json.dumps(j, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/sparse_curiosity_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    arms = ['intent_competence', 'intent_plain', 'pure_novelty', 'random_explore']
    jobs = []
    if args.stage == 'smoke':
        for arm in arms:
            jobs.append(dict(arm=arm, seed=0, steps=3000, eval_every=1000))
    elif args.stage == 's1':
        for arm in arms:
            for seed in range(4):
                jobs.append(dict(arm=arm, seed=seed, steps=24000, eval_every=2000))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {job_key(r['job']) for r in rows if isinstance(r.get('job'), dict) and 'error' not in r}
    todo = [j for j in jobs if job_key(j) not in done]
    print(f'Total {len(jobs)} jobs, already done {len(done)}, to run {len(todo)}', flush=True)

    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR:\n{r.get("error", "")[-1000:]}', flush=True)
            else:
                s = r['summary']
                print(f'[{i}/{len(todo)}] {r["arm"]:18s} s={r["seed"]} ({r["wall_s"]}s) minPair={r["local_pair_min"]} | '
                      f'zEx={s["z_ex_final"]:.3f} pExL={s["p_ex_late"]:.3f} deepP={s["deep_p_ex_late"]:.3f}(minF {s["deep_p_min_f_late"]:.3f}) '
                      f'r4L={s["roll4_late"]:.3f} selL={s["sens_sel_late"]:.3f} | goalHit early={s["mod_goal_hit_early"]:.3f} late={s["mod_goal_hit_late"]:.3f} fin={s["mod_goal_hit_final"]:.3f}', flush=True)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
