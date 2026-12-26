"""Minimal closed-loop intrinsic-motivation / curiosity proof-of-concept (Option: self-intent + competence curiosity).

Question: WITHOUT labels, expert action demos, contrastive or whitening losses, can an agent that sets its own
internal goals (from its own experience), plans via internal rollout, and learns online from real consequences
("越用越顺手") outperform random exploration and pure novelty-seeking curiosity in BOTH:
  - standardized goal-reaching success using ONLY its own internal map, and
  - internal map quality (factor readout, physical intervention selectivity)?

Four arms sharing identical world, seeds, network sizes, replay batch size and online gradient budget:
  intent_competence : goals chosen at the frontier of current model-predicted reachability (跳一跳够得着) + MPC
  intent_plain      : goals sampled uniformly from own experience buffer + MPC
  pure_novelty      : maximize ensemble forward-model disagreement (classic curiosity; expected noisy-TV risk)
  random_explore    : uniform random buttons

Cold start from random weights: NO clean pre-training classroom. Labels are used ONLY for external audit metrics,
never fed into the model's learning, goal generation or planning.
"""
import argparse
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

from youth_palace_lab import K, N_STATE, BASE_RULES, RULES, make_q, make_probe_bundle, readout_from_z
from local_causal_slots import LocalSlotModel, LocalSlotPredictor


class IntrinsicAgent(nn.Module):
    def __init__(self, obs_dim, l=4, ema=0.99):
        super().__init__()
        self.l = l
        self.base = LocalSlotModel(obs_dim, K, l, local_action=True, ema=ema)
        self.pred2 = LocalSlotPredictor(K, l, local_action=True)  # uncertainty/novelty head on detached z

    def encode(self, x, target=False):
        return self.base.encode(x, target)

    def predict(self, z, a):
        return self.base.predict(z, a)

    def ema_update(self):
        self.base.ema_update()


class EncoderShim:
    def __init__(self, agent, target=False):
        self.agent, self.target, self.l = agent, target, agent.l

    def encode(self, x, target=False):
        return self.agent.encode(x, target or self.target)


def plan_traj_min_aids(agent, z_cur, z_goal, a_vec_t, N_cand, H_plan, device):
    """Vectorized MPC: score each candidate sequence by MIN latent squared distance to goal over the H_plan trajectory.
    z_cur, z_goal: (B, K, l) in the same student encoder space -> returns (B,) best first action ids."""
    B = z_cur.shape[0]
    cand_aids = torch.randint(0, 16, (B, N_cand, H_plan), device=device)
    zr = z_cur.unsqueeze(1).expand(B, N_cand, K, agent.l).reshape(B * N_cand, K, agent.l)
    best_dist = None
    for h in range(H_plan):
        ah = a_vec_t[cand_aids[:, :, h].reshape(-1)]
        zr = agent.predict(zr, ah)
        zr_b = zr.reshape(B, N_cand, K, agent.l)
        d_h = ((zr_b - z_goal.unsqueeze(1)) ** 2).sum(dim=(2, 3))  # (B, N_cand)
        best_dist = d_h if best_dist is None else torch.minimum(best_dist, d_h)
    best_c = best_dist.argmin(dim=1)
    return cand_aids[torch.arange(B, device=device), best_c, 0]


def rollout_pred(model, z0, a_seq):
    # z0: (B,K,l), a_seq: (B,H,K) -> final latent (B,K,l)
    z = z0
    for h in range(a_seq.shape[1]):
        z = model.predict(z, a_seq[:, h])
    return z


def run_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    arm = job.get('arm', 'intent_competence')
    steps = int(job.get('steps', 8000))
    l = int(job.get('l', 4))
    lr = float(job.get('lr', 2e-3))
    ema = float(job.get('ema', 0.99))
    eval_every = int(job.get('eval_every', 1000))

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 100)

    Q = make_q(991)
    s_all_np = np.stack(np.unravel_index(np.arange(81), (3, 3, 3, 3)), axis=-1).astype(np.int64)
    sig_tab_np = (np.eye(3, dtype=np.float32)[s_all_np].reshape(81, 12) @ Q.T).astype(np.float32)
    sig_tab = torch.as_tensor(sig_tab_np, dtype=torch.float32, device=device)
    a_vec_np = np.array([[((aid >> 3) & 1), ((aid >> 2) & 1), ((aid >> 1) & 1), (aid & 1)] for aid in range(16)], dtype=np.float32)
    a_vec_t = torch.as_tensor(a_vec_np, dtype=torch.float32, device=device)
    next_tab_np = np.zeros((81, 16), dtype=np.int64)
    for sid in range(81):
        s = np.unravel_index(sid, (3, 3, 3, 3))
        for aid in range(16):
            a = a_vec_np[aid].astype(np.int64)
            ns = tuple(int(RULES[BASE_RULES[i]](s[i], int(a[i]))) for i in range(K))
            next_tab_np[sid, aid] = int(np.ravel_multi_index(ns, (3, 3, 3, 3)))
    next_tab = torch.as_tensor(next_tab_np, dtype=torch.long, device=device)

    agent = IntrinsicAgent(12, l=l, ema=ema).to(device)
    params = list(agent.base.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    opt2 = torch.optim.AdamW(agent.pred2.parameters(), lr=lr, weight_decay=0.0)

    # Probe-fit and test sets for pure external audit (labels never given to agent)
    probe_states = torch.arange(0, 81, device=device)
    x_all_states = sig_tab
    # fixed held-out state list for z_exact (evaluate on ALL 81 states using probes fit on disjoint 81? To avoid overlap fit probes on random noisy training obs? Fit probes on all 81 clean states is standard for synthetic check, but keep disjoint random split)
    pr_idx = torch.tensor(rng.choice(81, size=56, replace=False), device=device)
    te_idx = torch.tensor([i for i in range(81) if i not in set(pr_idx.cpu().tolist())], device=device)
    te_labels_np = np.stack(np.unravel_index(te_idx.cpu().numpy(), (3, 3, 3, 3)), axis=-1)
    pr_labels_np = np.stack(np.unravel_index(pr_idx.cpu().numpy(), (3, 3, 3, 3)), axis=-1)

    # Fixed counterfactual base states for intervention selectivity (probe-free)
    cf_s = rng.integers(0, 3, size=(256, K))
    cf_s_mod = []
    for j in range(K):
        m = cf_s.copy()
        m[:, j] = (m[:, j] + 1) % 3
        cf_s_mod.append(torch.as_tensor(np.ravel_multi_index(m.T, (3, 3, 3, 3)), dtype=torch.long, device=device))
    cf_base_t = torch.as_tensor(np.ravel_multi_index(cf_s.T, (3, 3, 3, 3)), dtype=torch.long, device=device)

    # Fixed test goals for standardized goal-reaching (drawn from fixed 81 states, stratified permutation per checkpoint fixed once)
    test_goal_sids = rng.choice(81, size=128, replace=True)
    test_goal_states = torch.as_tensor(test_goal_sids, dtype=torch.long, device=device)
    test_goal_labels = np.stack(np.unravel_index(test_goal_sids, (3, 3, 3, 3)), axis=-1)

    # Agent's own experience replay buffers (only self-collected real transitions)
    cap = 20000
    buf_x = torch.zeros((cap, 12), dtype=torch.float32, device=device)
    buf_xn = torch.zeros((cap, 12), dtype=torch.float32, device=device)
    buf_a = torch.zeros((cap, K), dtype=torch.float32, device=device)
    obs_hist = torch.zeros((cap, 12), dtype=torch.float32, device=device)  # past observed latents source for goals

    def evaluate(ep_step):
        agent.eval()
        with torch.no_grad():
            # 1) Factor readout via probes fitted on disjoint probe states
            z_pr = agent.encode(x_all_states[pr_idx])
            z_te = agent.encode(x_all_states[te_idx])
            # manual ridge to avoid make_probe_bundle using different labels array
            ztr_np = z_pr.cpu().numpy().astype(np.float64)
            zte_np = z_te.cpu().numpy().astype(np.float64)
            import itertools
            prs = np.zeros((K, K, l + 1, N_STATE))
            r2m = np.zeros((K, K))
            for i in range(K):
                xi = np.concatenate([ztr_np[:, i], np.ones((len(ztr_np), 1))], 1)
                for j in range(K):
                    X1 = np.concatenate([ztr_np[:, i], np.ones((len(ztr_np), 1))], 1)
                    Y = np.eye(N_STATE)[pr_labels_np[:, j]]
                    reg = 1e-3 * np.eye(l + 1); reg[-1, -1] = 0
                    W = np.linalg.solve(X1.T @ X1 + reg, X1.T @ Y)
                    prs[i, j] = W
                    r2m[i, j] = 1 - ((xi @ W - Y) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-12)
            best_p = max(itertools.permutations(range(K)), key=lambda p: sum(r2m[i, p[i]] for i in range(K)))
            s2f = [0] * K
            for i, j in enumerate(best_p):
                s2f[j] = i
            z_hat_p = np.zeros((len(zte_np), K, N_STATE))
            for f in range(K):
                i = s2f[f]
                xi = np.concatenate([zte_np[:, i], np.ones((len(zte_np), 1))], 1)
                z_hat_p[:, f] = xi @ prs[i, f]
            z_exact = float((z_hat_p.argmax(-1) == te_labels_np).all(1).mean())

            # 1-step prediction accuracy and 4-step open-loop rollout in STUDENT latent frame (probes fitted on student enc)
            with torch.no_grad():
                rr = np.random.default_rng(555)
                n_ch = 400
                cur_s = rr.integers(0, 81, n_ch)
                z_r = agent.encode(sig_tab[torch.as_tensor(cur_s, device=device)])
                roll_ex = {}
                for h in range(1, 5):
                    aid_np = rr.integers(0, 16, n_ch)
                    ah = a_vec_t[torch.as_tensor(aid_np, device=device)]
                    cur_s = next_tab[torch.as_tensor(cur_s, device=device), torch.as_tensor(aid_np, device=device)].cpu().numpy()
                    z_r = agent.predict(z_r, ah).detach()
                    if h in (1, 4):
                        z_np = z_r.cpu().numpy().astype(np.float64)
                        out_r = np.zeros((n_ch, K, N_STATE))
                        for f in range(K):
                            i = s2f[f]
                            xi = np.concatenate([z_np[:, i], np.ones((n_ch, 1))], 1)
                            out_r[:, f] = xi @ prs[i, f]
                        lbl = np.stack(np.unravel_index(cur_s, (3, 3, 3, 3)), axis=-1)
                        roll_ex[h] = round(float((out_r.argmax(-1) == lbl).all(1).mean()), 4)

            # 2) Intervention selectivity (probe-free)
            sens = np.zeros((K, K))
            z0 = agent.encode(sig_tab[cf_base_t])
            for j in range(K):
                z1 = agent.encode(sig_tab[cf_s_mod[j]])
                sens[:, j] = (z1 - z0).pow(2).sum(-1).sqrt().mean(0).cpu().numpy()
            sel_diag = float(np.mean([sens[i, i] ** 2 / max((sens[i] ** 2).sum(), 1e-12) for i in range(K)]))
            sens_off_ratio = float(np.mean([sens[i, j] for i in range(K) for j in range(K) if i != j]) / max(float(np.mean(np.diag(sens))), 1e-12))

            # 3) Standardized goal-reaching test: 128 parallel environments, planner uses ONLY latents (no labels)
            # Initial states: random states offset from goal states to ensure non-trivial starting positions
            init_sids = torch.as_tensor(rng.integers(0, 81, size=128), dtype=torch.long, device=device)
            # ensure initial state != goal state
            for b in range(128):
                if init_sids[b] == test_goal_states[b]:
                    init_sids[b] = (init_sids[b] + 1) % 81
            zg = agent.encode(sig_tab[test_goal_states], target=False)  # SAME student space as z_cur
            s_cur = init_sids.clone()
            z_cur = agent.encode(sig_tab[s_cur])
            d_init_per = (z_cur - zg).pow(2).sum(dim=(1, 2)).sqrt()
            d_min_per = d_init_per.clone()
            ever_hit = torch.zeros(len(s_cur), dtype=torch.bool, device=device)
            best_fac_match = torch.zeros(len(s_cur), device=device)
            N_cand = 128
            H = 6
            for _ in range(12):
                a_exec_aid = plan_traj_min_aids(agent, z_cur, zg, a_vec_t, N_cand, H, device)
                s_cur = next_tab[s_cur, a_exec_aid]
                ever_hit |= (s_cur == test_goal_states)
                z_cur = agent.encode(sig_tab[s_cur])
                d_now = (z_cur - zg).pow(2).sum(dim=(1, 2)).sqrt()
                d_min_per = torch.minimum(d_min_per, d_now)
                s_now_lbl = np.stack(np.unravel_index(s_cur.cpu().numpy(), (3, 3, 3, 3)), axis=-1)
                best_fac_match = torch.maximum(best_fac_match, torch.as_tensor((s_now_lbl == test_goal_labels).mean(1), dtype=torch.float32, device=device))
            dist_ratio_min = float((d_min_per / d_init_per.clamp(min=1e-6)).mean().item())
            ever_hit_rate = float(ever_hit.float().mean().item())
            best_factor_match = float(best_fac_match.mean().item())

        # Optimizer check before continuing training
        agent.train()
        return dict(step=ep_step, z_exact=round(z_exact, 4), p_exact=roll_ex[1], roll4_ex=roll_ex[4],
                    sens_sel=round(sel_diag, 4), sens_off=round(sens_off_ratio, 4),
                    goal_dist_ratio=round(dist_ratio_min, 4), goal_exact_hit=round(ever_hit_rate, 4), goal_factor_acc=round(best_factor_match, 4))

    agent.train()
    history = [evaluate(0)]
    s_cur = int(rng.integers(0, 81))
    n_buf = 0
    ptr = 0
    episode_goal = None
    H_goal = 12  # steps per self-generated goal episode
    N_cand = 128
    H_plan = 6
    lr_initial = lr

    for step in range(1, steps + 1):
        x_cur = sig_tab[s_cur]  # (12,)
        # ---- Choose action a_exec ----
        if arm.startswith('intent'):
            valid = min(n_buf, cap)
            if valid < 32:
                episode_goal = None
                a_aid = int(rng.integers(0, 16))  # warmup: random actions until goal memory is populated
            else:
                if (step - 1) % H_goal == 0 or episode_goal is None:
                    idx_pool = torch.randint(0, valid, (32,), device=device)
                    cand_goals_x = obs_hist[idx_pool]
                    with torch.no_grad():
                        cand_zg = agent.encode(cand_goals_x, target=False)  # student space, consistent with z_cur
                    if arm == 'intent_plain':
                        gi = int(rng.integers(0, 32))
                        episode_goal = cand_zg[gi:gi + 1].detach()
                    else:
                        with torch.no_grad():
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
            # Choose candidate action maximizing ensemble disagreement between pred and pred2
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
                if rng.random() < 0.05:
                    a_aid = int(rng.integers(0, 16))
                else:
                    a_aid = int(cand_aids[0, best_idx, 0].item())
        else:
            a_aid = int(rng.integers(0, 16))

        # ---- Execute action in real environment ----
        a_vec = a_vec_t[a_aid]
        s_next = int(next_tab[s_cur, a_aid].item())
        x_next = sig_tab[s_next]
        s_cur = s_next

        # ---- Store in replay and history buffers ----
        buf_x[ptr] = x_cur
        buf_a[ptr] = a_vec
        buf_xn[ptr] = x_next
        obs_hist[ptr] = x_cur
        ptr = (ptr + 1) % cap
        n_buf = min(n_buf + 1, cap)

        # ---- Online pure-MSE learning step (replay minibatch from OWN experience) ----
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

            # Uncertainty head trained on detached features (does not alter main encoder gradients)
            with torch.no_grad():
                zd = agent.encode(xb).detach()
                ztd = zt.detach()
            loss2 = F.mse_loss(agent.pred2(zd, ab), ztd)
            opt2.zero_grad(set_to_none=True)
            loss2.backward()
            opt2.step()

        if step % eval_every == 0 or step == steps:
            history.append(evaluate(step))

    # Summarize early vs late goal skill (average over checkpoints in first 25% vs last 25%, excluding step 0 baseline is also informative)
    k_third = max(1, len(history) // 4)
    early = history[1:1 + k_third] if len(history) > 1 + k_third else history[1:]
    late = history[-k_third:]
    def m(xs, key):
        return round(float(np.mean([x[key] for x in xs])), 4)
    return dict(
        job=job, arm=arm, seed=seed, steps=steps, wall_s=round(time.time() - t0, 1), history=history,
        summary=dict(
            z_exact_final=history[-1]['z_exact'], z_exact_mean_late=m(late, 'z_exact'),
            sens_sel_final=history[-1]['sens_sel'], sens_sel_mean_late=m(late, 'sens_sel'),
            goal_hit_first=history[1]['goal_exact_hit'] if len(history) > 1 else 0.0,
            goal_hit_late=m(late, 'goal_exact_hit'),
            goal_factor_late=m(late, 'goal_factor_acc'),
            goal_dist_ratio_late=m(late, 'goal_dist_ratio'),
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
    ap.add_argument('--out', default='results/first_principles/intrinsic_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    jobs = []
    if args.stage == 'smoke':
        for arm in ['intent_competence', 'intent_plain', 'pure_novelty', 'random_explore']:
            jobs.append(dict(arm=arm, seed=0, steps=1500, eval_every=500))
    elif args.stage == 's1_cold':
        for arm in ['intent_competence', 'intent_plain', 'pure_novelty', 'random_explore']:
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
                print(f'[{i}/{len(todo)}] ERROR:\n{r.get("error", "")[-800:]}', flush=True)
            else:
                s = r['summary']
                h_last = r['history'][-1]
                print(f'[{i}/{len(todo)}] {r["arm"]:18s} s={r["seed"]} ({r["wall_s"]}s) | '
                      f'goalHit 1st={s["goal_hit_first"]:.3f} late={s["goal_hit_late"]:.3f} facLate={s["goal_factor_late"]:.3f} dRat={s["goal_dist_ratio_late"]:.3f} | '
                      f'zExFin={s["z_exact_final"]:.3f} pExFin={h_last["p_exact"]:.3f} r4Fin={h_last["roll4_ex"]:.3f} sensFin={s["sens_sel_final"]:.3f}', flush=True)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
